"""확정 과제 Gold B 채점: Qwen(학습 없음) vs 파인튜닝 A(라벨 v2)·B(원본). goldb_채점.py와 같은 방식
(가중 Macro F1, 기준값 0.5, 층 안 bootstrap 2,000회 paired, 같은 시드).
사용: python score_confirm.py <프로젝트 루트> <Qwen 예측 csv> <출력 폴더>"""
import sys
import numpy as np
import pandas as pd

ROOT, CSV, OUT = sys.argv[1:4]
LABELS = ["고열", "구토·오심", "두통", "복통", "어지러움", "열상", "전신쇠약", "호흡곤란"]
val = pd.read_pickle(f"{ROOT}/data_in/labels_df.pkl")["val"]
ids = val["file_name"].str.replace(".json", "", regex=False).values
row = {d: i for i, d in enumerate(ids)}
g = pd.read_csv(f"{ROOT}/results/09_결과/gold_val.csv", dtype={"최종": str})
B = g[(g["AB"] == "B") & g["최종"].isin(["0", "1"])].copy()
B["r"] = B["대화ID"].map(row).astype(int); B["c"] = B["증상"].map(LABELS.index); B["y"] = B["최종"].astype(int)

q = pd.read_csv(CSV).set_index("대화ID")
assert set(B["대화ID"]) <= set(q.index), "Qwen 예측이 없는 대화가 있음"
QW = "Qwen 그대로 (qwen3.5:4b, 학습 없음)"
B[QW] = [bool(q.loc[d, s]) for d, s in zip(B["대화ID"], B["증상"])]
B["파인튜닝 확정 모델 A (라벨 v2)"] = np.load(f"{ROOT}/results/12_결과/라벨v2모델_val_prob.npy")[B["r"], B["c"]] >= 0.5
B["파인튜닝 추정 모델 B (원본 라벨)"] = np.load(f"{ROOT}/results/06_결과/원본모델_val_prob.npy")[B["r"], B["c"]] >= 0.5
models = [QW, "파인튜닝 확정 모델 A (라벨 v2)", "파인튜닝 추정 모델 B (원본 라벨)"]

def f1(y, p, w):
    tp = (w * (p & (y == 1))).sum(); fp = (w * (p & (y == 0))).sum(); fn = (w * (~p & (y == 1))).sum()
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)

def macro(df, m, weighted=True):
    out = {s: f1(d["y"].values, d[m].values, d["가중치"].values if weighted else np.ones(len(d)))
           for s, d in ((s, df[df["증상"] == s]) for s in LABELS)}
    return np.mean(list(out.values())), out

point = {m: macro(B, m) for m in models}
rs = np.random.RandomState(20261116)
groups = [ix.values for _, ix in B.groupby(["증상", "층"]).groups.items()]
boot = {m: [] for m in models}
for _ in range(2000):
    d = B.loc[np.concatenate([rs.choice(gi, len(gi), replace=True) for gi in groups])]
    for m in models: boot[m].append(macro(d, m)[0])
boot = {m: np.array(v) for m, v in boot.items()}

summary = pd.DataFrame([{"방식": m, "Gold B 가중 Macro F1": round(point[m][0], 3),
                         "95% 하한": round(np.percentile(boot[m], 2.5), 3), "95% 상한": round(np.percentile(boot[m], 97.5), 3),
                         "비가중 Macro F1": round(macro(B, m, False)[0], 3)} for m in models]).set_index("방식")
diff = []
for a in models[1:]:
    d = boot[a] - boot[QW]; lo, hi = np.percentile(d, [2.5, 97.5])
    diff.append({"비교": f"{a} − Qwen", "차이": round(point[a][0] - point[QW][0], 3), "95% 하한": round(lo, 3), "95% 상한": round(hi, 3),
                 "판정": "더 나음 (구간 전부 양수)" if lo > 0 else ("더 나쁨" if hi < 0 else "차이를 확인하지 못함")})
diff = pd.DataFrame(diff)
per = pd.DataFrame({m: point[m][1] for m in models}).round(3)
print(f"Gold B {len(B)}칸, 대화 {B['대화ID'].nunique()}개, Qwen 실패 {int((~q['ok']).sum())}건")
print(summary.to_string()); print(); print(diff.to_string(index=False)); print(); print(per.to_string())
print("\nQwen 처리 시간(초): 평균", round(q["초"].mean(), 2), "중앙값", round(q["초"].median(), 2), "최대", round(q["초"].max(), 2))
summary.to_csv(f"{OUT}/비교_확정_GoldB.csv", encoding="utf-8-sig")
diff.to_csv(f"{OUT}/비교_확정_GoldB_차이.csv", index=False, encoding="utf-8-sig")
per.to_csv(f"{OUT}/비교_확정_GoldB_증상별.csv", encoding="utf-8-sig")
