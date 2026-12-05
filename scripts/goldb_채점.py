"""Gold B 최종 채점 (계획_판단규칙_v2.md 6절): 가중 Macro F1, 기준값 0.5, 층 안 bootstrap 2,000회 paired."""
import sys
import numpy as np
import pandas as pd

ROOT = sys.argv[1]
OUT = sys.argv[2]
LABELS = ["고열", "구토·오심", "두통", "복통", "어지러움", "열상", "전신쇠약", "호흡곤란"]

val = pd.read_pickle(f"{ROOT}/data_in/labels_df.pkl")["val"]
ids = val["file_name"].str.replace(".json", "", regex=False).values
tr_ids = pd.read_pickle(f"{ROOT}/data_in/labels_df.pkl")["train"]["file_name"].str.replace(".json", "", regex=False)
dates = pd.Series(np.concatenate([ids, tr_ids.values])).str.extract(r"_(\d{8})$")[0].dropna()
print("통화 날짜 범위:", dates.min(), "~", dates.max(), f"({len(dates)}건 중 날짜 있음)")

probs = {"원본 모델": np.load(f"{ROOT}/results/06_결과/원본모델_val_prob.npy"),
         "3개 수정 모델(07)": np.load(f"{ROOT}/results/07_결과/정리모델_3개_val_prob.npy"),
         "라벨 v2 모델": np.load(f"{ROOT}/results/12_결과/라벨v2모델_val_prob.npy")}
assert all(len(p) == len(ids) for p in probs.values())

g = pd.read_csv(f"{ROOT}/results/09_결과/gold_val.csv", dtype={"최종": str})
B = g[(g["AB"] == "B") & g["최종"].isin(["0", "1"])].copy()
print("Gold B 칸:", len(B), "/ 사람 판정:", (B["최종출처"] == "사람").sum())
row = {d: i for i, d in enumerate(ids)}
B["r"] = B["대화ID"].map(row); assert B["r"].notna().all()
B["c"] = B["증상"].map({s: j for j, s in enumerate(LABELS)})
B["y"] = B["최종"].astype(int)
for m, P in probs.items():
    B[m] = P[B["r"].astype(int).values, B["c"].values] >= 0.5


def f1(y, pred, w):
    tp = (w * (pred & (y == 1))).sum(); fp = (w * (pred & (y == 0))).sum(); fn = (w * (~pred & (y == 1))).sum()
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def macro(df, m, weighted=True):
    out = {}
    for s in LABELS:
        d = df[df["증상"] == s]
        w = d["가중치"].values if weighted else np.ones(len(d))
        out[s] = f1(d["y"].values, d[m].values, w)
    return np.mean(list(out.values())), out


models = list(probs)
point = {m: macro(B, m) for m in models}
unw = {m: macro(B, m, False)[0] for m in models}

rs = np.random.RandomState(20261116)
groups = [idx.values for _, idx in B.groupby(["증상", "층"]).groups.items()]
boot = {m: [] for m in models}
for _ in range(2000):
    take = np.concatenate([rs.choice(gi, len(gi), replace=True) for gi in groups])
    d = B.loc[take]
    for m in models:
        boot[m].append(macro(d, m)[0])
boot = {m: np.array(v) for m, v in boot.items()}

rows = []
for m in models:
    lo, hi = np.percentile(boot[m], [2.5, 97.5])
    rows.append({"모델": m, "Gold B 가중 Macro F1": round(point[m][0], 4), "95% 하한": round(lo, 4), "95% 상한": round(hi, 4),
                 "Gold B 비가중 Macro F1": round(unw[m], 4)})
summary = pd.DataFrame(rows).set_index("모델")
diff = []
for a, b in [("라벨 v2 모델", "원본 모델"), ("라벨 v2 모델", "3개 수정 모델(07)"), ("3개 수정 모델(07)", "원본 모델")]:
    d = boot[a] - boot[b]; lo, hi = np.percentile(d, [2.5, 97.5])
    diff.append({"비교": f"{a} − {b}", "차이": round(point[a][0] - point[b][0], 4), "95% 하한": round(lo, 4), "95% 상한": round(hi, 4),
                 "판정": "더 나음 (구간 전부 양수)" if lo > 0 else ("더 나쁨" if hi < 0 else "차이를 확인하지 못함")})
diff = pd.DataFrame(diff)
per = pd.DataFrame({m: point[m][1] for m in models}).round(3)
print(summary.to_string()); print(); print(diff.to_string(index=False)); print(); print(per.to_string())
summary.to_csv(f"{OUT}/점수_GoldB_macro.csv", encoding="utf-8-sig")
diff.to_csv(f"{OUT}/점수_GoldB_차이.csv", index=False, encoding="utf-8-sig")
per.to_csv(f"{OUT}/점수_GoldB_증상별.csv", encoding="utf-8-sig")
