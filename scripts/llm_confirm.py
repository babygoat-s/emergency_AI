"""확정 과제 비교: 로컬 LLM(qwen3.5:4b, 학습 없음)에게 '신고자가 실제로 말한 증상만' 고르게 하고 Gold B로 채점할 예측을 만든다.
Gold B 대화(198개)만 처리. 대화는 맥 안에서만 처리(127.0.0.1 Ollama). 결과 파일에는 대화 원문을 넣지 않는다.
지시문은 Gold B를 보기 전에 한 번 쓰고 고치지 않는다.
사용: python llm_confirm.py <프로젝트 루트> <출력 csv>
"""
import json, sys, time, urllib.request
import pandas as pd

ROOT, OUT = sys.argv[1], sys.argv[2]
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
    "너는 119 구급 신고 통화를 읽고, 신고자가 통화에서 실제로 말한 환자의 증상을 고르는 사람이다.\n"
    "아래 8개 증상 중 신고자가 직접 말했거나, 대원이 그 증상을 물었을 때 신고자가 그렇다고 답한 증상만 골라라.\n"
    "대원이 묻기만 하고 신고자가 확인하지 않았거나, 신고자가 아니라고 답한 증상은 넣지 않는다.\n"
    "사고 상황·나이·병력으로 추측하지 않는다. 말하지 않은 증상은 넣지 않는다. 해당 없으면 빈 목록.\n\n"
    + "\n".join(f"- {k}: {v}" for k, v in DEF.items())
    + '\n\nJSON으로만 답한다. 예: {"증상": ["두통", "어지러움"]}'
)
SPK = {0: "대원", 1: "신고자"}

val = pd.read_pickle(f"{ROOT}/data_in/labels_df.pkl")["val"].reset_index(drop=True)
row = {d.replace(".json", ""): i for i, d in enumerate(val["file_name"])}
g = pd.read_csv(f"{ROOT}/results/09_결과/gold_val.csv", dtype={"최종": str})
ids = sorted(g[(g["AB"] == "B") & g["최종"].isin(["0", "1"])]["대화ID"].unique())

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
for k, d in enumerate(ids):
    i = row[d]; t0 = time.time()
    try:
        r = ask(dialogue(val.loc[i, "utterances"])); got = json.loads(r["message"]["content"]).get("증상", []); ok = True
    except Exception:
        got, ok, r = [], False, {}
    rows.append({"row": i, "대화ID": d, "ok": ok, "초": round(time.time() - t0, 2), **{s: int(s in got) for s in LABELS}})
    if k % 20 == 0:
        print(k, flush=True); pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
print("done", len(rows))
