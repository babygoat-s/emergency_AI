"""Gold Val 만들기: Qwen과 무관한 채점 기준 400칸 (계획_판단규칙_v2.md 1절).

흐름
1. `val_cells` → `sample_gold`: Val 전체 칸에서 증상마다 50칸(층화 무작위) + A/B 나누기
2. `old_claude_table` → `attach_old_claude`: 대회 때 Claude 판정이 있는 칸은 재사용
3. `judge_api`: 나머지 칸을 Claude API로 판정(같은 지시문 `judge_prompt`, A/B/C/D). 결과는 jsonl에 쌓아 끊겨도 이어서
4. `pick_review` / `write_review_xlsx`: 사람 검수용 엑셀(대화 원문은 여기에만)
5. `finalize` / `weighted_error`: gold_val.csv(원문 없음)와 원래 라벨의 가중 오류율
6. `load_gold`: 4·5단계용 읽기. 기본은 A만 돌려주고, B는 최종 보고 때만

기존 src 함수는 고치지 않고 가져다 쓴다. 원본(data_in, labels_df.pkl)은 읽기만 한다.
Mac에서 돌린다(torch 필요 없음): SYMPTOM_FINAL_ROOT=<프로젝트 폴더> python3 -m src.gold <단계>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from . import config
from .data import dialogue_ids, symptom_matrix
from .judge_prompt import SYSTEM, build_user_prompt
from .text import show_dialogue

SEED = 20261116
STRATA = {"라벨1": 25, "라벨0·단어": 18, "라벨0·무단어": 7}
# A로 보낼 칸 수(층마다). 나머지는 B → 증상마다 A 25 / B 25
N_A = {"라벨1": 13, "라벨0·단어": 9, "라벨0·무단어": 3}

OUT = f"{config.RESULTS_DIR}/09_결과"
SAMPLE_CSV = f"{OUT}/gold_표본.csv"
API_JSONL = f"{OUT}/claude_api_판정.jsonl"
GOLD_CSV = f"{OUT}/gold_val.csv"
REVIEW_XLSX = f"{OUT}/검수_gold.xlsx"
ERROR_CSV = f"{OUT}/원래라벨_오류율.csv"

API_MODEL = "claude-sonnet-5-5"
API_KEY_FILE = os.path.expanduser("~/.config/anthropic/api_key")

# 세부 판정 → 최종(1 / 0 / 애매). 세부는 새 판정이면 A/B/C/D, 기존 판정이면 원래 Claude 값
# 애매(간접) 칸은 채점에서 뺀다. 사람 판정(호소/대원질문/부정/없음)도 같은 표로 바꾼다
API_NAMES = {"A": "호소", "B": "대원질문", "C": "없음", "D": "부정"}
OLD_VALUES = ["호소", "직접", "간접", "대원질문·부정", "없음"]  # 구토·오심을 합칠 때 앞쪽이 우선
TO_FINAL = {"A": "1", "B": "0", "C": "0", "D": "0",
            "호소": "1", "직접": "1", "간접": "애매", "대원질문·부정": "0", "없음": "0",
            "대원질문": "0", "부정": "0"}
HUMAN_CHOICES = ["호소", "대원질문", "부정", "없음", "모르겠음"]


# ─────────────────────────────────────────────
# 1. 칸과 표본
# ─────────────────────────────────────────────
def val_cells(val_df, labels=config.LABELS, keywords=config.SYMPTOM_KEYWORDS):
    """Val 전체 칸(대화 × 증상). 열: 대화ID, 증상, 원래라벨, 단어, 층, 대화(읽기용 녹취록)."""
    ids = dialogue_ids(val_df)
    dia = val_df["utterances"].apply(show_dialogue).values
    Y = symptom_matrix(val_df["symptom"], labels)
    rows = []
    for j, s in enumerate(labels):
        kw = pd.Series(dia).str.contains(keywords[s], regex=True).values.astype(int)
        y = Y[:, j].astype(int)
        layer = np.where(y == 1, "라벨1", np.where(kw == 1, "라벨0·단어", "라벨0·무단어"))
        rows.append(pd.DataFrame({"대화ID": ids, "증상": s, "원래라벨": y, "단어": kw, "층": layer, "대화": dia}))
    return pd.concat(rows, ignore_index=True)


def pool_sizes(cells):
    """증상 × 층별 전체 칸 수 (가중치 분자)."""
    return cells.groupby(["증상", "층"]).size().rename("전체칸")


def sample_gold(cells, strata=STRATA, n_a=N_A, seed=SEED):
    """증상 × 층마다 단순 무작위로 뽑고, 섞은 순서의 앞쪽 n_a칸을 A, 나머지를 B로."""
    rs = np.random.RandomState(seed)
    sizes = pool_sizes(cells)
    parts = []
    for s in config.LABELS:
        for layer, n in strata.items():
            pool = cells[(cells["증상"] == s) & (cells["층"] == layer)]
            assert len(pool) >= n, f"{s}/{layer} 칸이 {len(pool)}개라 {n}개를 못 뽑음"
            pick = pool.iloc[rs.permutation(len(pool))[:n]].copy()  # 이미 섞인 순서
            pick["AB"] = ["A"] * n_a[layer] + ["B"] * (n - n_a[layer])
            pick["가중치"] = sizes[(s, layer)] / n
            parts.append(pick)
    g = pd.concat(parts, ignore_index=True)
    g["layer_order"] = g["층"].map({k: i for i, k in enumerate(strata)})
    g["sym_order"] = g["증상"].map({k: i for i, k in enumerate(config.LABELS)})
    return g.sort_values(["sym_order", "layer_order", "AB"]).drop(columns=["layer_order", "sym_order"]).reset_index(drop=True)


def check_sample(g):
    """증상마다 50칸, 라벨1 25 / 라벨0 25, A 25 / B 25인지. 표를 돌려주고 어긋나면 멈춘다."""
    t = g.groupby("증상").agg(칸=("대화ID", "size"), 라벨1=("원래라벨", "sum"),
                             A=("AB", lambda x: (x == "A").sum()), 단어있는라벨0=("층", lambda x: (x == "라벨0·단어").sum()))
    t["라벨0"] = t["칸"] - t["라벨1"]
    t["B"] = t["칸"] - t["A"]
    ok = (t["칸"] == 50).all() and (t["라벨1"] == 25).all() and (t["A"] == 25).all()
    assert ok, f"표본 구성이 규칙과 다름\n{t}"
    assert not g.duplicated(["대화ID", "증상"]).any(), "같은 칸이 두 번 뽑힘"
    return t[["칸", "라벨1", "라벨0", "단어있는라벨0", "A", "B"]]


# ─────────────────────────────────────────────
# 2. 대회 때 Claude 판정 재사용
# ─────────────────────────────────────────────
def old_claude_table(path=config.VAL_CLAUDE_JUDGE):
    """시트 '전체판정' → 8개 증상 기준 (대화ID, 증상, 기존판정=원래 Claude 값). 판정을 정할 수 없는 구토·오심 칸은 뺀다.

    구토·오심: 원본 '구토'·'오심' 판정 중 OLD_VALUES 순서로 앞선 값(호소 > 직접 > 간접 > 대원질문·부정 > 없음)을 쓴다.
    단 호소·직접·간접이 하나도 없고 한쪽만 판정이 있으면, 다른 쪽을 모르므로 새로 판정한다.
    """
    v = pd.read_excel(path, sheet_name="전체판정")
    v["대화ID"] = v["대화ID"].astype(str).str.replace(".json", "", regex=False)
    assert v["판정"].isin(OLD_VALUES).all(), "알 수 없는 기존 판정 값이 있음"
    to8 = {m: s for s, ms in config.MERGE.items() for m in ms}
    v["증상8"] = v["증상"].map(lambda s: to8.get(s, s))
    rows = []
    for (did, s8), x in v.groupby(["대화ID", "증상8"]):
        pick = min(set(x["판정"]), key=OLD_VALUES.index)
        if (pick not in ("호소", "직접", "간접") and s8 in config.MERGE
                and x["증상"].nunique() < len(config.MERGE[s8])):
            continue  # 한쪽만 판정, 호소 아님 → 다른 쪽을 모름 → 새로 판정
        rows.append((did, s8, pick))
    return pd.DataFrame(rows, columns=["대화ID", "증상", "기존판정"])


def attach_old_claude(g, old):
    out = g.merge(old, on=["대화ID", "증상"], how="left")
    assert len(out) == len(g)
    return out


# ─────────────────────────────────────────────
# 3. Claude API 판정 (공식 SDK `anthropic`)
# ─────────────────────────────────────────────
# Sonnet 5.5는 temperature를 받지 않고(400), 생각을 끌 수 없다(between_tools 제외). 그래서 effort를 low로 두고,
# 생각 토큰까지 들어가도록 max_tokens를 넉넉히 준다. 답에서 text 블록의 첫 A~D 글자를 읽는다.
# 안전 분류기가 거절하면 서버가 다른 모델로 다시 돌린다(fallbacks="default"). 실제로 답한 모델은 '모델' 열에 남긴다.
def _client():
    from anthropic import Anthropic
    if os.environ.get("ANTHROPIC_API_KEY") or not os.path.exists(API_KEY_FILE):
        return Anthropic()  # 환경변수 또는 `ant auth login` 프로필
    with open(API_KEY_FILE) as f:
        return Anthropic(api_key=f.read().strip())


def _msgs(dialogue, symptom):
    return [{"role": "user", "content": build_user_prompt(dialogue, symptom)}]


def count_tokens(rows, model=API_MODEL):
    """입력 토큰 수(무료 count_tokens API). rows: 대화, 증상 열이 있는 표."""
    c = _client()
    return sum(c.messages.count_tokens(model=model, system=SYSTEM, messages=_msgs(d, s)).input_tokens
               for d, s in zip(rows["대화"], rows["증상"]))


def _read_jsonl(path):
    if not os.path.exists(path):
        return {}
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[(r["대화ID"], r["증상"])] = r
    return out


def load_api(path=API_JSONL):
    """저장한 API 판정 기록 → 표(대화ID, 증상, 답, 글자, 모델, stop, 입력토큰, 출력토큰). 없으면 빈 표."""
    d = _read_jsonl(path)
    return pd.DataFrame(d.values()) if d else pd.DataFrame(columns=["대화ID", "증상", "글자"])


def _ask(c, dialogue, symptom, model, max_tokens):
    r = c.beta.messages.create(model=model, max_tokens=max_tokens, system=SYSTEM, messages=_msgs(dialogue, symptom),
                               output_config={"effort": "low"},
                               betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    raw = "".join(getattr(b, "text", "") for b in r.content if b.type == "text")
    letter = None if r.stop_reason == "refusal" else next((ch for ch in raw.strip().upper() if ch in API_NAMES), None)
    return letter, raw, r


def judge_api(rows, path=API_JSONL, model=API_MODEL, max_tokens=2048):
    """칸마다 A/B/C/D 한 글자. 이미 jsonl에 있는 칸은 건너뛴다. 반환: 판정 기록 표(새판정 열 포함).

    A~D를 못 읽으면 한 번 더 묻고, 그래도 없으면 글자=None(사람 검수로 보냄).
    """
    c = _client()
    done = _read_jsonl(path)
    todo = [(r.대화ID, r.증상, r.대화) for r in rows.itertuples() if (r.대화ID, r.증상) not in done]
    print(f"판정할 칸 {len(rows)} 중 새로 {len(todo)}")
    with open(path, "a", encoding="utf-8") as f:
        for i, (did, s, dia) in enumerate(todo, 1):
            for _ in range(2):
                letter, raw, r = _ask(c, dia, s, model, max_tokens)
                if letter:
                    break
            u = r.usage
            rec = {"대화ID": did, "증상": s, "답": raw, "글자": letter, "모델": r.model, "stop": r.stop_reason,
                   "입력토큰": u.input_tokens, "출력토큰": u.output_tokens}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
    done = _read_jsonl(path)
    t = pd.DataFrame([done[(r.대화ID, r.증상)] for r in rows.itertuples()])
    t["새판정"] = t["글자"].map(API_NAMES)
    return t


# ─────────────────────────────────────────────
# 4. 사람 검수
# ─────────────────────────────────────────────
def pick_review(g, n_total=100, n_random=20, consistency_low=False, seed=SEED):
    """검수할 칸 고르기 (규칙 1-5). g에는 세부, 세부출처, Claude최종(1/0/애매/NaN), Qwen라벨('1'/'0') 열이 있어야 한다.

    반환: 검수 칸 표(검수이유 열 포함). 무작위 칸은 400칸 전체에서 먼저 뽑는다(일치율 보고용).
    """
    rs = np.random.RandomState(seed + 1)
    pick = {}
    for i in rs.permutation(len(g))[:n_random]:
        pick[i] = "무작위"

    def add(idx, why, cap):
        for i in idx:
            if len(pick) >= cap:
                break
            pick.setdefault(i, why)

    add(g.index[g["세부"].isna()].tolist(), "Claude 답 없음", n_total)
    add(g.index[g["Claude최종"] == "애매"].tolist(), "애매(간접)", n_total)
    dis = g.index[g["Claude최종"].isin(["0", "1"]) & (g["Claude최종"] != g["Qwen라벨"])].tolist()
    room = n_total - len(pick)
    if len(set(dis) - set(pick)) > room:  # 증상마다 고르게 줄인다
        by_s = {s: [i for i in rs.permutation(dis) if g.at[i, "증상"] == s and i not in pick] for s in config.LABELS}
        order = []
        while any(by_s.values()):
            for s in config.LABELS:
                if by_s[s]:
                    order.append(by_s[s].pop(0))
        dis = order
    add(dis, "Claude·Qwen 엇갈림", n_total)
    if consistency_low:
        old = rs.permutation(g.index[g["세부출처"] == "기존Claude"].tolist()).tolist()
        add(old[:20], "기존 판정 확인", n_total)
    add(rs.permutation(len(g)).tolist(), "무작위(채움)", n_total)
    r = g.loc[sorted(pick)].copy()
    r["검수이유"] = [pick[i] for i in r.index]
    return r


def write_review_xlsx(review, path=REVIEW_XLSX, seed=SEED):
    """검수자용 엑셀. Claude 판정·Qwen 확률·A/B는 넣지 않는다(눈가림). 순서는 섞는다."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    r = review.sample(frac=1, random_state=seed + 2).reset_index(drop=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "검수"
    head = ["번호", "대화ID", "증상", "증상 뜻", "대화", "사람 판정", "메모"]
    ws.append(head)
    for k, x in enumerate(r.itertuples(), 1):
        ws.append([k, x.대화ID, x.증상, config.SYMPTOM_DEF[x.증상], x.대화, None, None])
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDEBF7")
    for col, w in zip("ABCDEFG", [6, 36, 10, 30, 90, 14, 30]):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"' + ",".join(HUMAN_CHOICES) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"F2:F{len(r) + 1}")
    ws.freeze_panes = "A2"

    guide = wb.create_sheet("안내")
    for line in [
        "이 파일은 Gold Val 사람 검수용입니다. 칸 하나 = 대화 1건 × 증상 1개입니다.",
        "질문: 이 통화에서 환자에게 그 증상이 있다고 '신고자 쪽'이 말했습니까? (대원은 119 상황요원, 신고자는 환자 본인 또는 보호자)",
        "F열 '사람 판정'에서 하나를 고릅니다.",
        "  호소: 신고자가 그 증상을 직접 말했거나 같은 뜻의 표현을 했다 (대원 질문에 '네'라고 답한 경우 포함)",
        "  대원질문: 대원이 물어보기만 했고, 신고자의 답이 없거나 분명하지 않다",
        "  부정: 신고자가 그 증상이 없다고 분명히 부정했다",
        "  없음: 그 증상에 대한 언급이 없다",
        "  모르겠음: 판단하기 어렵다 (메모에 이유를 적어 주세요)",
        "대화 원문이 들어 있으니 이 파일은 깃에 올리거나 밖으로 공유하지 마세요.",
        "다 하면 파일 이름을 바꾸지 말고 같은 자리(results/09_결과/)에 저장해 주세요.",
    ]:
        guide.append([line])
    guide.column_dimensions["A"].width = 120
    wb.save(path)
    print("저장:", path, len(r), "칸")


def read_review(path=REVIEW_XLSX):
    """검수 엑셀 → (대화ID, 증상, 사람판정). 빈칸은 뺀다."""
    t = pd.read_excel(path, sheet_name="검수", dtype={"대화ID": str})
    t = t.rename(columns={"사람 판정": "사람판정"})[["대화ID", "증상", "사람판정"]]
    t = t[t["사람판정"].notna()]
    bad = set(t["사람판정"]) - set(HUMAN_CHOICES)
    assert not bad, f"검수 값이 선택지와 다름: {bad}"
    return t


# ─────────────────────────────────────────────
# 5. 최종 표와 가중 오류율
# ─────────────────────────────────────────────
GOLD_COLS = ["대화ID", "증상", "원래라벨", "층", "단어", "가중치", "세부", "세부출처",
             "사람판정", "최종", "최종출처", "AB"]


def finalize(g, human=None):
    """최종(1/0/애매) = 사람 판정(모르겠음 제외)이 있으면 사람, 없으면 Claude(세부). 사람이 없으면 최종출처 = 'Claude(임시)'.

    g에는 세부 열이 있어야 한다. 반환 표에 Claude최종(세부만으로 정한 값)도 붙인다.
    """
    g = g.drop(columns=[c for c in ["사람판정"] if c in g]).copy()
    if human is not None and len(human):
        g = g.merge(human, on=["대화ID", "증상"], how="left")
    else:
        g["사람판정"] = np.nan
    g["Claude최종"] = g["세부"].map(TO_FINAL)
    use_h = g["사람판정"].notna() & (g["사람판정"] != "모르겠음")
    g["최종"] = np.where(use_h, g["사람판정"].map(TO_FINAL), g["Claude최종"])
    g["최종출처"] = np.where(use_h, "사람", "Claude(임시)")
    return g


def weighted_error(g, n_boot=2000, seed=SEED):
    """증상별 원래 라벨의 가중 오류율(층화 역수 가중) + 층 안 bootstrap 95% 구간. 최종이 애매·빈칸인 칸은 뺀다.

    층 안에서는 유효 칸의 평균을 쓰고, 층끼리는 층 전체 칸 수(N층)로 가중한다(애매 칸은 층 안에서 무작위로 빠진다고 가정).
    """
    rs = np.random.RandomState(seed + 3)
    n_all = g.groupby("증상").size()
    g = g.copy()
    g["N층"] = g["가중치"] * g.groupby(["증상", "층"])["가중치"].transform("size")  # 뽑은 칸 기준 → 층 전체 칸 수
    g = g[g["최종"].isin(["0", "1"])].copy()
    g["오류"] = (g["원래라벨"].astype(str) != g["최종"]).astype(float)

    def rates(x):
        by = x.groupby("층").agg(m=("오류", "mean"), N=("N층", "first"))
        all_ = (by["m"] * by["N"]).sum() / by["N"].sum()
        neg = by.drop(index="라벨1", errors="ignore")
        r0 = (neg["m"] * neg["N"]).sum() / neg["N"].sum()
        return all_, by.loc["라벨1", "m"], r0

    rows = []
    for s in config.LABELS:
        x = g[g["증상"] == s]
        est = rates(x)
        boots = []
        for _ in range(n_boot):
            bx = pd.concat([grp.iloc[rs.randint(0, len(grp), len(grp))] for _, grp in x.groupby("층")])
            boots.append(rates(bx)[0])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"증상": s, "유효 칸": len(x), "애매 칸": int(n_all[s] - len(x)), "가중 오류율": est[0], "95% 하한": lo, "95% 상한": hi,
                     "라벨1 쪽 오류율(있음인데 근거 없음)": est[1], "라벨0 쪽 오류율(없음인데 호소)": est[2],
                     "비가중 오류율": x["오류"].mean(),
                     "사람 판정 칸": int((x["최종출처"] == "사람").sum())})
    return pd.DataFrame(rows).set_index("증상").round(3)


# ─────────────────────────────────────────────
# 6. 4·5단계용 읽기 (B 접근 막기)
# ─────────────────────────────────────────────
def load_gold(path=GOLD_CSV, part="A", final_report=False):
    """part='A'(기본) / 'B' / 'all'. B나 all은 7단계 최종 보고에서만: final_report=True를 줘야 한다."""
    assert part in ("A", "B", "all")
    if part != "A" and not final_report:
        raise PermissionError("Gold B는 7단계 최종 보고에만 씁니다. 정말 최종 보고라면 final_report=True를 주세요.")
    g = pd.read_csv(path, dtype={"대화ID": str}, encoding="utf-8-sig")
    if (g["최종출처"] == "Claude(임시)").any():
        print(f"주의: 최종 판정 중 {(g['최종출처'] == 'Claude(임시)').sum()}칸은 사람 검수 전 임시값(Claude)")
    return g if part == "all" else g[g["AB"] == part].reset_index(drop=True)
