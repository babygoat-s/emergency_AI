"""서비스 백엔드의 KoELECTRA 코드(app/models/koelectra.py) 그대로, 같은 300건 대화 1건씩 처리 시간 (캐시 없음, CPU)."""
import json, os, sys, time, statistics as st
BE, TEXTS, PT, OUT = sys.argv[1:5]
sys.path.insert(0, BE); os.chdir(BE)
from app.config import Settings
from app.models.koelectra import KoElectraClassifier
import torch
s = Settings(); s.symptom_model_path = PT
clf = KoElectraClassifier(s)
texts = json.load(open(TEXTS))
for t in texts[:5]: clf.predict(t)  # 예열
secs = []
for t in texts:
    t0 = time.perf_counter(); clf.predict(t); secs.append(time.perf_counter() - t0)
model = clf._runtime[0]
row = {"장치": "cpu", "스레드": torch.get_num_threads(), "건수": len(secs), "평균 초": round(st.mean(secs), 4),
       "중앙값 초": round(st.median(secs), 4), "최대 초": round(max(secs), 4),
       "파라미터 수": sum(p.numel() for p in model.parameters()), "파일 MB": round(os.path.getsize(os.path.realpath(PT)) / 1e6)}
print(row)
json.dump(row, open(OUT, "w"), ensure_ascii=False)
