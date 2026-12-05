# emergency_AI

119 상담원 보조 서비스 **일링구**의 증상 분류 모델입니다.
신고 통화 녹취록을 읽고 신고자가 말한 증상 8가지(고열, 구토·오심, 두통, 복통, 어지러움, 열상, 전신쇠약, 호흡곤란)를 찾습니다.

- 백엔드: [emergency_backend](https://github.com/babygoat-s/emergency_backend)
- 프론트엔드: [emergency_frontend](https://github.com/babygoat-s/emergency_frontend)

## 결과

Gold B 200칸으로 채점했습니다. 라벨 수정 규칙과 모델을 모두 정한 뒤에 한 번만 열어 본 평가용 정답입니다.

| 모델 | Macro F1 (가중) | 95% 구간 |
|---|---|---|
| 원본 라벨로 학습 | 0.601 | 0.531 ~ 0.749 |
| 3개 증상만 수정 | 0.786 | 0.708 ~ 0.872 |
| 라벨 v2 (최종) | **0.829** | 0.760 ~ 0.901 |

학습 없이 LLM을 쓰는 경우와도 비교했습니다. 둘 다 같은 맥북(M2, 16GB)에서 돌렸습니다.

| | KoELECTRA 파인튜닝 | Qwen3.5 4B (학습 없음) |
|---|---|---|
| 추정 Macro F1 (Val 300건) | 0.68 | 0.60 |
| 확정 Macro F1 (Gold B) | 0.83 | 0.76 |
| 대화 1건 처리 시간 | 0.13초 | 2.3초 |

전신쇠약은 라벨을 고치지 못해서 F1이 0.27로 낮습니다. 증상별 점수와 그래프는 `results/`에 있습니다.

## 진행 과정

1. **라벨 확인**: 처음 모델이 놓친 1,521칸 중 92%는 대화에 그 증상 이야기가 없었습니다. 원래 라벨에는 신고자가 말한 증상과 구급대원이 상황을 보고 붙인 증상이 섞여 있었습니다.
2. **모델을 둘로 나눔**: 원래 라벨로 학습한 추정 모델은 말하지 않은 증상을 추정하고, 라벨을 고쳐 학습한 확정 모델은 말한 증상만 찾습니다.
3. **라벨 수정**: Qwen3-14B에게 칸마다 "신고자가 이 증상을 말했나?"를 물었습니다. 판정 확률이 0.9 이상일 때만 고쳤고, 애매한 칸은 학습에서 뺐습니다.
   - 열상은 피가 나거나 찢어졌다고 말한 대화면 라벨을 지우지 않았습니다.
   - 전신쇠약은 고치지 않았습니다.
4. **학습**: `monologg/koelectra-base-v3-discriminator`에 선형층 하나를 붙였습니다. 긴 대화는 512토큰 조각(128토큰 겹침)으로 나누고, 조각별 점수 중 최댓값을 씁니다.

학습 설정은 BCE(pos_weight), AdamW 3e-5, 3 에폭, 배치 8대화이고 Colab A100에서 모델 하나에 40분 정도 걸립니다.

## 폴더

```
src/        설정, 데이터, 학습·평가 코드 (경로와 숫자는 config.py에서만 수정)
notebooks/  00~08 단계별 실행 노트북 (Colab + Google Drive)
serving/    백엔드에 붙이는 분류기 (symptom_model.py)
results/    점수표, 그래프
docs/       라벨 수정 전에 정해 둔 판단 규칙
```

라벨 v2 학습, Gold A/B 채점, LLM 비교 노트북(09~12)은 정리해서 추가할 예정입니다.

## 실행

```bash
pip install -r requirements.txt
```

- Colab에서는 노트북 첫 셀이 Drive를 연결하고 프로젝트 폴더를 잡습니다.
- 로컬에서는 환경변수 `SYMPTOM_FINAL_ROOT`에 프로젝트 폴더를 넣고 `drive.mount` 셀을 건너뛰면 됩니다.
- 입력 파일 `data_in/labels_df.pkl`은 AI Hub 데이터로 만든 것이라 저장소에 없습니다.

백엔드에서는 이렇게 씁니다.

```python
from serving.symptom_model import KoElectraSymptomModel

clf = KoElectraSymptomModel("A_label_v2.pt")
clf.predict("배가 너무 아파요. 아까 두 번 토했어요.")
# [{'code': 'abdominal_pain', 'label': '복통', 'score': 0.97, 'evidence': '배가 너무 아파요.'}, ...]
```

모델 가중치(약 450MB)는 용량 때문에 올리지 않았습니다.

## 데이터

AI Hub [119 지능형 신고접수 음성 인식 데이터](https://www.aihub.or.kr/)의 서울 구급 통화(학습 29,200 / 검증 3,640 대화)를 썼습니다.
이용 조건 때문에 원본과 원본으로 만든 파일은 저장소에 넣지 않았습니다.
