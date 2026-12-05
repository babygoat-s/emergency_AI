# 화자 분류 모델 (Wav2Vec 2.0)

통화 음성에서 잘라 낸 발화 구간 하나를 받아 **화자 0 / 화자 1**(119 대원 / 신고자)을 고르는 이진 분류기입니다. 2026 데이터·AI 크리에이터 캠프 예선(Mission 2)에서 학습했고, 서비스에서는 백엔드 `app/models/wav2vec2_speakers.py`가 같은 구조로 가중치를 불러옵니다.

## 구조

```mermaid
flowchart LR
    W["발화 구간 음성<br/>16kHz · 최대 4초<br/>(B, T)"] --> CNN
    subgraph W2V["facebook/wav2vec2-base (영어 LibriSpeech 사전학습)"]
        direction LR
        CNN["CNN 특징 추출기<br/>7층 · 20ms 프레임<br/>❄ 동결"] --> PROJ["Feature Projection<br/>512 → 768<br/>🔥 학습"]
        PROJ --> L18["Transformer 1~8층<br/>❄ 동결"]
        L18 --> L912["Transformer 9~12층<br/>🔥 학습"]
    end
    L912 --> POOL["마스크 평균 풀링<br/>패딩 프레임 제외<br/>(B, 768)"]
    POOL --> HEAD["Linear 768→256 · GELU<br/>Dropout 0.1 · Linear 256→2<br/>🔥 학습"]
    HEAD --> OUT["화자 0 / 1<br/>(B, 2)"]

    classDef frozen fill:#EEF1F6,stroke:#9AA3B2,color:#1F2937
    classDef train fill:#14213D,stroke:#14213D,color:#FFFFFF
    class CNN,L18 frozen
    class PROJ,L912,HEAD train
```

- 학습 파라미터 **28,944,642 / 94,569,090 (30.6%)**. 아래층은 일반적인 음향 표현을 그대로 쓰고, 위 4층과 분류기만 화자 구분에 맞게 조정합니다.
- 발화 길이가 제각각이라 `attention_mask`로 패딩을 표시하고, 평균을 낼 때 패딩 프레임을 뺍니다.
- 녹음 구간이 짧아 SpecAugment(학습 중 일부 구간 가리기)는 끕니다.

## 학습

| 항목 | 값 |
|---|---|
| 데이터 | AI Hub 119 지능형 신고접수 음성 인식 데이터(서울 구급 2022). Train 29,200통화 → 발화 889,358개, Val 3,640통화 → 111,947개 |
| 클래스 비율 | Train 화자0 427,161 / 화자1 462,197, Val 53,845 / 58,102 (거의 균형) |
| 최적화 | AdamW, weight decay 0.01, 학습률 백본 1e-4 · 분류기 5e-4 (새로 만든 층에 더 크게) |
| 스케줄 | 전체 20,847 step 중 처음 5%(1,042) warmup → 선형 감소 |
| 기타 | batch 128, 3 epoch, fp16 · TF32, gradient clipping 1.0, Val 정확도 최고 시점 저장 |
| 환경 | Colab A100 40GB, epoch당 약 57분 |

| epoch | Train loss | Train acc | Val loss | Val acc | Val Macro F1 |
|---|---|---|---|---|---|
| 1 | 0.2310 | 0.8902 | 0.1968 | 0.9044 | 0.9044 |
| 2 | 0.1707 | 0.9185 | 0.1772 | 0.9117 | 0.9117 |
| 3 | 0.1534 | 0.9258 | 0.1722 | **0.9166** | **0.9165** |

Val loss가 끝까지 내려가 과적합 신호는 약합니다. 원본 로그: `../results/S1_화자모델_학습로그.csv`

## 다른 모델과 비교 (같은 Val 111,947 발화)

| 모델 | Val 정확도 | F1 | A100 학습 시간 |
|---|---|---|---|
| **Wav2Vec 2.0 (선정)** | **91.66%** | 0.9165 (Macro) | 2시간 50분 |
| ResNet18 + Log-Mel | 90.65% | 0.9126 (신고자 클래스) | 1시간 45분 |
| MFCC 통계 + MLP | 85.46% | 0.8532 (Macro) | 약 25분 |

원음을 직접 받는 Wav2Vec 2.0이 가장 정확했습니다. 스펙트로그램을 이미지처럼 보는 ResNet18은 1%p 낮았고, 시간 순서를 통계로 뭉개는 MFCC+MLP는 6%p 낮았습니다. `../results/S2_화자모델_비교.csv`

## 파일

| 파일 | 내용 |
|---|---|
| `model.py` | `Wav2Vec2SpeakerClassifier` |
| `inference.py` | 음성 폴더 + 발화 구간 JSON → `파일, 시작, 끝, 화자` CSV. GPU가 있으면 fp16 |
| `mission2_train.ipynb` | 학습 노트북 (Colab). 데이터 경로는 `DATA_DIR`로 바꿔 두었습니다 |
| `requirements.txt` | 필요 패키지 |

```bash
pip install -r requirements.txt
python inference.py --audio_dir <wav 폴더> --label_dir <json 폴더> --ckpt_path <가중치.pth> --output pred.csv
```

가중치(약 380MB)와 음성 데이터는 용량·이용 조건 때문에 저장소에 없습니다.

## 한계

- **영어 사전학습:** `wav2vec2-base`는 영어 낭독 음성으로 사전학습했습니다. 한국어가 포함된 다국어 모델(XLS-R 등)과 비교하지 않았습니다.
- **짧은 입력:** 최대 4초만 보므로 긴 발화의 뒷부분은 쓰지 않습니다. 1초 안팎의 짧은 대답("네")은 틀리기 쉽습니다.
- **서비스 환경 차이:** 대회 점수는 사람이 자른 발화 구간 기준입니다. 서비스에서는 VAD가 자른 구간을 쓰므로, 배포 사이트 20통화에서 신고자 구간 정답률은 69%였습니다.
