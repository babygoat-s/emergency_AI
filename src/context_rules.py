"""증상 단어가 나온 발화에 '맥락 표시'를 다는 규칙 (NegEx/ConText 방식을 한국어에 맞게 단순화).

목적: 라벨 오류의 원인(대원 질문만 있음, 부정, 외상 맥락)을 칸 단위로 숫자로 만든다.
모델이나 LLM을 쓰지 않고 정규식만 쓴다(torch 필요 없음). 대화 원문은 결과에 남기지 않는다.

- `mark_utterances(utts, symptom)`: 증상 단어가 나온 발화마다 표시(화자, 질문, 부정, 대원 질문→신고자 '아니' 응답, 외상 단어)
- `cell_features(utts, symptom)`: 위 표시를 칸(대화 × 증상) 하나로 모은 특징과 '패턴' 한 가지
- `has_trauma(utts)`: 대화 전체에 외상 맥락 단어가 있는지
- `blood_contexts(utts)` / `laceration_guard(utts)`: 라벨 v2 열상 안전장치(피 표현의 맥락 분류 → 신고자가 다쳐서 난 피를 말했는지)

한계(알고 쓸 것): 정규식이라 '아니 머리가 아파요'의 감탄사 '아니'는 부정으로 보지 않도록 앞쪽 '아니'는 무시하지만,
그 밖의 반어·돌려 말하기는 못 잡는다. 질문은 '?'가 없으면 어미(-나요, -신가요, -세요 등)로 추정한다.
"""
import re

from . import config
from .text import clean_utterances

DAEWON, SINGOJA = 0, 1   # config.SPEAKER_NAMES: 0=대원, 1=신고자

# ── 외상 맥락 단어 (두통·열상 오류 원인용). 요청 목록 + 과거형 변형(다쳤·다친) ──
TRAUMA_RE = re.compile(r"넘어|다쳐|다쳤|다친|부딪|까졌|까져|찢어")

# ── 질문 ──
# 확실한 질문 어미 ('?'가 없어도 질문으로 본다)
# ('열이 나요', '피가 나요'는 진술이라 '나요'는 앞에 한글이 붙은 때만: '아프나요', '있나요')
_Q_STRONG_END = re.compile(r"((?<=[가-힣])나요|신가요|은가요|인가요|ㄴ가요|던가요|ㅂ니까|습니까|니까|까요|는지요|셨나요)\s*[.]?\s*$")
# 대원이 말했을 때만 질문으로 보는 약한 어미 (신고자가 '아파요'라고 말하는 것과 구별이 안 되어서)
_Q_WEAK_END = re.compile(r"(세요|셨어요|있어요|없어요|해요|죠|지요|건가요|거예요)\s*[.]?\s*$")


def is_question(text, speaker):
    """'?'가 있거나 질문 어미로 끝나면 질문. 약한 어미는 대원 발화일 때만."""
    t = text.strip()
    if "?" in t:
        return True
    if _Q_STRONG_END.search(t):
        return True
    return speaker == DAEWON and bool(_Q_WEAK_END.search(t))


# ── 부정 ──
# 증상 단어 '뒤' 20자 안에 이 단어가 있으면 부정. '안'은 안녕·안에·안심 같은 낱말은 제외
_NEG_AFTER = re.compile(r"(?<![가-힣])안(?!녕|에|쪽|심|전|내|정|으|의)\s?[가-힣]|않|없|아니|괜찮")
# 증상 단어 '바로 앞' 6자 안의 '안 ', '전혀 ', '하나도 ' ('안 어지러워요')
_NEG_BEFORE = re.compile(r"(?<![가-힣])(안|전혀|하나도)\s?$")
# 증상 뜻 자체에 '안·없·못'이 들어 있는 표현은 부정이 아니다. 부정 검사 전에 지운다
_INTRINSIC = {
    "전신쇠약": re.compile(r"(기운|힘|기력|맥)(이|은|도)?\s?((하나도|전혀|너무|많이|좀|정말|아주|진짜|막|완전)\s)*(없|안\s?나|빠)"),
    "구토·오심": re.compile(r"속(이|은)?\s?안\s?좋|속이\s?안\s?편"),
    "호흡곤란": re.compile(r"숨(이|을|도)?\s?(안|못)\s?[가-힣]|호흡(이|을)?\s?(안|못)"),
}

# 절(문장 조각)이 끝나는 곳: 부정 단어 검사는 증상 단어가 든 절 안에서만 한다 ('숨쉬기 힘들고 속이 안 좋아서' → 숨의 절은 '힘들고')
_CLAUSE_END = re.compile(r"[,.?!]|(?<=[가-힣])(고|서|는데|인데|은데|지만|며|면서|니까)(?=\s|$)")
_SENT_END = re.compile(r"[.?!]")

# config.SYMPTOM_KEYWORDS는 넓게 잡아 가짜 일치가 있다. 아래에 해당하면 증상 단어로 세지 않는다
_FALSE_HIT = {
    "어지러움": re.compile(r"(넘|떨|미끄러|찢|깨|벌|흩|뒤집|부러|갈라|무너|내려앉)어지"),          # 넘어지다, 떨어지다...
    "고열": re.compile(r"열\s?(?:흘|쇠|려|리|어|렸|차|명|개|분|시|살|한|두|세|네|다섯|여섯|일곱|여덟|아홉|번|사람|군데|가지|\d)"   # 열흘·열 살·열한 시
                      r"|[가-힣]열(?:심|정|렬|악)|열(?:심|정|렬|악)"),
}

# ── 대원 질문에 대한 신고자의 응답 ──
_LEAD = re.compile(r"^((아|어|음|저|그)[,.\s]+)+")           # 앞의 감탄사(아, 어, 음...) 제거
_ANS_NO = re.compile(r"^\W*(아니|아뇨|아녜|없|안\s?[가-힣]|괜찮)")
_ANS_YES = re.compile(r"^\W*(네|예|응|맞|그래|그렇|있어|있습)")
ANSWER_LOOKAHEAD = 3   # 대원 질문 뒤 몇 발화 안에서 첫 신고자 발화를 응답으로 볼지


def _first_hit(text, symptom, rx):
    """증상 단어 첫 일치. 가짜 일치(넘어지다의 '어지', 열 살의 '열' 등)는 건너뛴다."""
    fh = _FALSE_HIT.get(symptom)
    bad = [x.span() for x in fh.finditer(text)] if fh else []
    for m in rx.finditer(text):
        # 가짜 낱말 안에 든 일치만 제외한다(가짜 낱말과 겹치되 낱말 안에 있을 때)
        if not any(a <= m.start() < b for a, b in bad):
            return m
    return None


def _is_negated(text, m, symptom, whole_sentence=False):
    """증상 단어 일치 m 주변에 부정 표시가 있는가. (질문 여부는 호출한 쪽에서 따로 처리)

    기본은 증상 단어 뒤 20자, 그 절 안에서만. whole_sentence=True(대원 질문)면 문장 끝까지 본다
    ('열 나거나 코로나 격리 중인 사항은 없으신 거죠?'는 멀리 있는 '없'이 질문 전체를 부정으로 만든다).
    """
    intr = _INTRINSIC.get(symptom)
    t = intr.sub(lambda x: "·" * len(x.group()), text) if intr else text   # 증상 뜻 속 '없·안'을 가림
    before = t[max(0, m.start() - 6):m.start()]
    rest = t[m.end():]
    if whole_sentence:
        e = _SENT_END.search(rest)
        after = rest[:e.start()] if e else rest
    else:
        e = _CLAUSE_END.search(rest)
        after = rest[:e.start()] if e else rest
        after = after[:20]
    return bool(_NEG_BEFORE.search(before) or _NEG_AFTER.search(after))


def _classify_answer(text):
    """신고자 응답: 'no' / 'yes' / None. 앞 감탄사는 무시하고 문장 첫머리로 판단."""
    t = _LEAD.sub("", text.strip())
    if _ANS_NO.search(t):
        return "no"
    if _ANS_YES.search(t):
        return "yes"
    return None


def has_trauma(utts):
    """대화 전체에 외상 맥락 단어가 있는가."""
    return any(TRAUMA_RE.search(t) for _, _, t in clean_utterances(utts))


def mark_utterances(utts, symptom, keywords=config.SYMPTOM_KEYWORDS):
    """증상 단어가 나온 발화마다 표시 한 줄(dict). 발화가 없으면 빈 리스트.

    열: 순번(정리 후 번호), 화자, 질문, 부정, 아니응답(대원 질문 뒤 신고자가 '아니'), 네응답, 외상
    부정은 질문이 아닌 발화에서만 센다('열은 없으세요?'는 부정이 아니라 대원의 질문).
    """
    rx = re.compile(keywords[symptom])
    others = [re.compile(rg) for s2, rg in keywords.items() if s2 != symptom]
    items = clean_utterances(utts)
    rows = []
    for k, (_, u, t) in enumerate(items):
        m = _first_hit(t, symptom, rx)
        if not m:
            continue
        sp = u.get("speaker")
        q = is_question(t, sp)
        neg_here = _is_negated(t, m, symptom, whole_sentence=(sp == DAEWON and q))
        neg = (not q) and neg_here
        multi = q and any(o.search(t) for o in others)   # '어지러우세요, 기운이 없어요?'처럼 증상을 나열한 질문
        ans = None
        if sp == DAEWON and q and not multi:   # 대원 질문 → 이어지는 첫 신고자 발화를 응답으로 본다. 나열 질문은 응답을 어느 증상 것으로 볼지 몰라 건너뜀
            for _, u2, t2 in items[k + 1:k + 1 + ANSWER_LOOKAHEAD]:
                if u2.get("speaker") == SINGOJA:
                    ans = _classify_answer(t2)
                    break
            if neg_here and ans:   # '열은 없으세요?' → '네'는 '없다', '아니요'는 '있다'
                ans = "no" if ans == "yes" else "yes"
        rows.append({"순번": k, "화자": sp, "질문": q, "부정": neg,
                     "아니응답": ans == "no", "네응답": ans == "yes", "나열질문": multi,
                     "외상": bool(TRAUMA_RE.search(t))})
    return rows


def cell_features(utts, symptom, keywords=config.SYMPTOM_KEYWORDS):
    """칸(대화 × 증상) 특징. 패턴은 아래 순서로 한 가지만 붙는다.

    키워드없음   : 증상 단어가 대화에 없음
    신고자긍정   : 신고자가 부정·질문 아닌 문장으로 말했거나, 대원 질문에 '네'라고 답함 (부정은 없음)
    혼합         : 위의 긍정과 부정(또는 '아니' 응답)이 함께 있음
    부정만       : 부정 또는 '아니' 응답만 있음
    대원질문만   : 대원이 물었을 뿐 신고자 긍정도 부정도 확인 안 됨
    기타         : 위에 안 맞음(대원이 진술한 경우 등)
    """
    rows = mark_utterances(utts, symptom, keywords)
    n = len(rows)
    sing_assert = sum(r["화자"] == SINGOJA and not r["질문"] and not r["부정"] for r in rows)
    dae_q = sum(r["화자"] == DAEWON and r["질문"] for r in rows)
    yes_ans = sum(r["네응답"] for r in rows)
    pos = (sing_assert + yes_ans) > 0
    neg = sum(r["부정"] for r in rows) + sum(r["아니응답"] for r in rows)
    if n == 0:
        pat = "키워드없음"
    elif pos and neg:
        pat = "혼합"
    elif pos:
        pat = "신고자긍정"
    elif neg:
        pat = "부정만"
    elif dae_q:
        pat = "대원질문만"
    else:
        pat = "기타"
    return {
        "키워드_발화수": n,
        "신고자_발화수": sum(r["화자"] == SINGOJA for r in rows),
        "대원질문_수": dae_q,
        "부정_수": sum(r["부정"] for r in rows),
        "아니응답_수": sum(r["아니응답"] for r in rows),
        "네응답_수": yes_ans,
        "신고자긍정": int(pos),
        "패턴": pat,
        "외상_키워드발화": int(any(r["외상"] for r in rows)),
    }


# ── 열상 안전장치 (라벨 v2, config.LACERATION_GUARD_WORDS, 근거: docs/열상_안전장치_근거.md) ──
def blood_contexts(utts, words=config.LACERATION_GUARD_WORDS):
    """피 표현이 나온 발화마다 (맥락 유형, 화자). 맥락 = 그 발화 + 앞뒤 1발화.

    유형 순서: 내부출혈 → 코피(그 발화) → 그 발화에 외상 단어면 '외상' → 앞뒤의 다른 제외 유형 → 앞뒤에 외상 단어면 '외상' → '맥락 없음'
    코피는 구급활동일지 분류에서 열상과 다른 항목이라 외상이 있어도 제외한다.
    """
    t = [(u["text"], u["speaker"]) for u in utts]
    ex = words["제외"]
    out = []
    for i, (s, sp) in enumerate(t):
        if not re.search(words["피"], s):
            continue
        ctx = " ".join(x[0] for x in t[max(0, i - 1): i + 2])
        if re.search(ex["내부출혈"], ctx):
            typ = "내부출혈"
        elif re.search(ex["코피"], s):
            typ = "코피"
        elif re.search(words["외상"], s):
            typ = "외상"
        else:
            typ = next((n for n in ("생리", "혈변·하혈·혈뇨", "토혈·객혈") if re.search(ex[n], ctx)), None) \
                  or ("외상" if re.search(words["외상"], ctx) else "맥락 없음")
        out.append((typ, sp))
    return out


def laceration_guard(utts, words=config.LACERATION_GUARD_WORDS):
    """신고자가 외상 맥락의 피를 말했거나 열상 단어(찢·베인·그었)를 말했으면 True (안전장치 G3)."""
    if any(typ == "외상" and sp == SINGOJA for typ, sp in blood_contexts(utts, words)):
        return True
    caller = " ".join(u["text"] for u in utts if u["speaker"] == SINGOJA)
    return bool(re.search(words["열상"], caller))
