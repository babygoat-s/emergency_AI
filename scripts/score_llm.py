"""LLM 추정 결과를 원래 정답으로 채점하고, 같은 300건에서 추정 모델 B·확정 모델 A·키워드와 비교."""
import re, sys
import numpy as np
import pandas as pd

ROOT, CSV, OUT = sys.argv[1:4]
LABELS = ["고열", "구토·오심", "두통", "복통", "어지러움", "열상", "전신쇠약", "호흡곤란"]
KW = {
    "고열": r"열|체온|뜨거|뜨겁|[34]\d(?:\.\d)? ?도",
    "구토·오심": r"토[했하해한할]|토를|토 했|게[웠워우]|구토|올렸|토사|토가|메스|울렁|속이 안 ?좋|토할 ?것|구역|느글|미식|토하려|토할라",
    "두통": r"머리|두통|골치",
    "복통": r"배[가를]? |배가|복통|명치|아랫배|윗배|복부|배 아|뱃속|배꼽",
    "어지러움": r"어지|어질|핑 ?돌|핑 ?도|빙빙|현기|어찔",
    "열상": r"찢|베[였여이었인어]|열상|피[가를]|피 ?나|출혈|꿰매|봉합",
    "전신쇠약": r"기운|힘이 ?없|힘 ?없|축 ?처|못 ?일어|처져|처지|기력|쇠약|늘어져|맥이 ?없|힘을 못|힘이 빠",
    "호흡곤란": r"숨|호흡|헐떡|가쁘|가빠|헉헉|헥헥",
}
val = pd.read_pickle(f"{ROOT}/data_in/labels_df.pkl")["val"].reset_index(drop=True)
r = pd.read_csv(CSV)
idx = r["row"].values
Y = np.array([[int(bool(set(val.loc[i, "symptom"] or []) & ({"구토", "오심"} if s == "구토·오심" else {s}))) for s in LABELS] for i in idx])
txt = [" ".join(str(x.get("text") or "") for x in (val.loc[i, "utterances"] or [])) for i in idx]
kw = np.array([[bool(re.search(KW[s], t)) for s in LABELS] for t in txt])

pred = {"키워드 규칙": kw,
        "LLM 그대로 (qwen3.5:4b, 추정 포함 지시)": r[LABELS].values.astype(bool),
        "파인튜닝 추정 모델 B": (np.load(f"{ROOT}/results/06_결과/원본모델_val_prob.npy") >= 0.5)[idx],
        "파인튜닝 확정 모델 A": (np.load(f"{ROOT}/results/12_결과/라벨v2모델_val_prob.npy") >= 0.5)[idx]}

def prf(y, p):
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0)

hidden = (Y == 1) & ~kw
rows = []
for m, P in pred.items():
    s = [prf(Y[:, j], P[:, j]) for j in range(8)]
    rows.append({"방식": m, "Macro F1": round(np.mean([x[2] for x in s]), 3),
                 "Macro 정밀도": round(np.mean([x[0] for x in s]), 3), "Macro 재현율": round(np.mean([x[1] for x in s]), 3),
                 "단어 없는 정답 맞힌 비율": round(P[hidden].mean(), 3),
                 "대화당 고른 증상 수": round(P.sum(1).mean(), 2)})
res = pd.DataFrame(rows).set_index("방식")
print(f"300건, 원래 정답 '있음' {int(Y.sum())}칸, 그중 대화에 단어 없는 칸 {int(hidden.sum())}칸")
print(f"정답 대화당 증상 수 {Y.sum(1).mean():.2f} / LLM 실패 {int((~r['ok']).sum())}건")
print(res.to_string())
per = pd.DataFrame({m: [round(prf(Y[:, j], P[:, j])[2], 3) for j in range(8)] for m, P in pred.items()}, index=LABELS)
print(per.to_string())
print("\nLLM 처리 시간(초): 평균", round(r["초"].mean(), 2), "중앙값", round(r["초"].median(), 2), "최대", round(r["초"].max(), 2))
# 대화 단위 짝지은 부트스트랩: 같은 대화 묶음을 다시 뽑아 Macro F1 차이의 95% 구간
def macro(y, p):
    return np.mean([prf(y[:, j], p[:, j])[2] for j in range(8)])
rng = np.random.RandomState(42)
names = list(pred)
llm = names[1]
boot = {m: [] for m in names if m != llm}
for _ in range(2000):
    b = rng.randint(0, len(Y), len(Y))
    base = macro(Y[b], pred[llm][b])
    for m in boot:
        boot[m].append(macro(Y[b], pred[m][b]) - base)
ci = pd.DataFrame([{"비교": f"{m} − LLM", "차이": round(macro(Y, pred[m]) - macro(Y, pred[llm]), 3),
                    "95% 하한": round(np.percentile(v, 2.5), 3), "95% 상한": round(np.percentile(v, 97.5), 3)}
                   for m, v in boot.items()]).set_index("비교")
print("\n부트스트랩 2,000회 (대화 단위)\n" + ci.to_string())
ci.to_csv(f"{OUT}/비교_LLM추정_신뢰구간.csv", encoding="utf-8-sig")
res.to_csv(f"{OUT}/비교_LLM추정_300건.csv", encoding="utf-8-sig")
per.to_csv(f"{OUT}/비교_LLM추정_300건_증상별.csv", encoding="utf-8-sig")
