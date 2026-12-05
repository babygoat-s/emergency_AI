"""사실 확인 1: 로컬 LLM(qwen3.5:4b, 학습 없음)에게 '추정 포함'으로 증상을 고르게 하고 원래 정답으로 채점.
대화는 맥 안에서만 처리(127.0.0.1 Ollama). 결과 파일에는 대화 원문을 넣지 않는다.
사용: python llm_estimate.py <프로젝트 루트> <출력 폴더> <건수>
"""
import json, sys, time, urllib.request
import numpy as np
import pandas as pd

ROOT, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
LABELS = ["고열", "구토·오심", "두통", "복통", "어지러움", "열상", "전신쇠약", "호흡곤란"]
DEF = {
    "고열": "열이 남, 체온이 높음, 몸이 뜨거움",
    "구토·오심": "토함, 또는 메스꺼움·속이 울렁거림",
    "두통": "머리가 아픔",
    "복통": "배가 아픔, 명치·아랫배 통증",
    "어지러움": "어지러움, 핑 돎, 빙빙 돎",
    "열상": "피부가 찢어지거나 베여서 피가 남",
    "전신쇠약": "기운이 없음, 힘이 빠져 못 움직임, 축 처짐",
    "호흡곤란": "숨이 참, 숨을 잘 못 쉼, 호흡이 힘듦",
}
SYSTEM = (
    "너는 119 구급 신고 통화를 읽고 환자의 증상을 판단하는 응급의료 전문가다.\n"
    "아래 8개 증상 중 이 환자에게 있을 가능성이 높은 증상을 모두 골라라.\n"
    "신고자가 증상 이름을 직접 말하지 않았더라도, 사고 상황·나이·병력·행동으로 보아 있을 가능성이 높으면 포함한다.\n"
    "가능성이 낮으면 넣지 않는다. 해당 없으면 빈 목록.\n\n"
    + "\n".join(f"- {k}: {v}" for k, v in DEF.items())
    + '\n\nJSON으로만 답한다. 예: {"증상": ["두통", "어지러움"]}'
)
SPK = {0: "대원", 1: "신고자"}

val = pd.read_pickle(f"{ROOT}/data_in/labels_df.pkl")["val"].reset_index(drop=True)
idx = np.sort(np.random.RandomState(20261205).choice(len(val), N, replace=False))

def dialogue(u):
    return "\n".join(f"{SPK.get(x.get('speaker'), x.get('speaker'))}: {str(x.get('text') or '').strip()}"
                     for x in (u or []) if str(x.get("text") or "").strip())

def ask(text):
    body = {"model": "qwen3.5:4b", "stream": False, "think": False, "format": "json",
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "통화:\n" + text}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)

rows = []
for k, i in enumerate(idx):
    t0 = time.time()
    try:
        r = ask(dialogue(val.loc[i, "utterances"]))
        got = json.loads(r["message"]["content"]).get("증상", [])
        ok = True
    except Exception as e:
        got, ok, r = [], False, {}
    dt = time.time() - t0
    rows.append({"row": int(i), "대화ID": val.loc[i, "file_name"].replace(".json", ""), "ok": ok, "초": round(dt, 2),
                 "입력토큰": r.get("prompt_eval_count"), **{s: int(s in got) for s in LABELS}})
    if k % 20 == 0:
        print(k, f"{dt:.1f}s", flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/llm_추정_예측.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(rows).to_csv(f"{OUT}/llm_추정_예측.csv", index=False, encoding="utf-8-sig")
print("done", len(rows))
