# emergency_AI: 119 신고 통화 증상·화자 분류 모델

119 상담원 보조 서비스 **일링구**의 AI 저장소입니다. 두 모델의 학습 코드, 노트북, 결과표가 들어 있습니다.

- **증상 분류 (KoELECTRA):** 신고 통화 녹취록을 읽고 증상 8개를 찾습니다. 이 문서의 1~6장.
- **화자 분류 (Wav2Vec 2.0):** 발화 음성이 119 대원인지 신고자인지 고릅니다. 7장과 [`speaker/`](speaker/).

- 백엔드(서비스 연결): [emergency_backend](https://github.com/babygoat-s/emergency_backend)
- 화면: [emergency_frontend](https://github.com/babygoat-s/emergency_frontend)

## 요약

| 항목 | 내용 |
|---|---|
| 문제 | 통화 텍스트 → 증상 8개 다중 라벨 분류 (고열, 구토·오심, 두통, 복통, 어지러움, 열상, 전신쇠약, 호흡곤란) |
| 데이터 | AI Hub 119 지능형 신고접수 음성 인식 데이터(서울 구급, 2022년). Train 29,200 / Val 3,640 통화. **저장소에 포함하지 않음** |
| 모델 | `monologg/koelectra-base-v3-discriminator` 전체 층 파인튜닝 + 선형층. 512토큰 조각(겹침 128)의 증상별 최댓값 |
| 핵심 발견 | 원래 라벨의 상당수가 통화 내용과 맞지 않음 → 라벨을 고친 **확정 모델**과 원래 라벨 그대로의 **추정 모델** 두 개로 나눔 |
| 최종 성능 | 확정 모델 Gold B 가중 Macro F1 **0.829** (95% 구간 0.760~0.901). 같은 모델을 원래 라벨로 학습하면 0.601 |
| 화자 분류 | Wav2Vec 2.0 base 상위 4층 + 분류기 학습. Val 111,947 발화 정확도 **91.66%** (ResNet18 90.65%, MFCC+MLP 85.46%) |
| 서비스 속도 | CPU 2스레드, 통화 1건 평균 **0.13초** (`results/14_속도_KoELECTRA.json`) |

![최종 성능](docs/figures/09_GoldB_최종성능.png)

## 아키텍처

### ① 서비스 전체에서 AI의 위치

```mermaid
flowchart LR
    CALL([📞 신고 통화 음성<br/>16kHz])

    subgraph SPEECH["음성 처리"]
        direction TB
        STT["전사<br/>faster-whisper small<br/>(통화 후 large-v3-turbo로 재확인)"]
        VAD["말소리 구간 검출<br/>VAD"]
        SPK["화자 분류<br/>Wav2Vec 2.0<br/>상담원 / 신고자 / 미확인"]
        VAD --> SPK
    end

    subgraph SYMPTOM["증상 분류"]
        direction TB
        A["확정 모델<br/>KoELECTRA · 라벨 v2<br/>A_label_v2.pt"]
        B["추정 모델<br/>KoELECTRA · 원래 라벨<br/>B_original.pt"]
    end

    subgraph ADVICE["상담 조언 · 요약"]
        direction TB
        RAG["매뉴얼 검색<br/>multilingual-e5-small + Chroma"]
        LLM["로컬 LLM<br/>Qwen3.5 4B (Ollama)"]
        RAG --> LLM
    end

    CALL --> STT
    CALL --> VAD
    STT --> MERGE["화자가 붙은 전사"]
    SPK --> MERGE
    MERGE --> A
    MERGE --> B
    MERGE --> RAG
    A --> UI1["말한 증상 표시"]
    B --> UI2["[추정: 증상] 확인하세요"]
    LLM --> UI3["확인 질문 추천 · 통화 요약"]

    classDef ours fill:#14213D,stroke:#14213D,color:#FFFFFF
    classDef out fill:#FDECEE,stroke:#D62839,color:#1F2937
    class A,B,SPK ours
    class UI1,UI2,UI3 out
```

모든 모델은 서버 안에서 실행하며 통화 내용을 외부 AI 서비스로 보내지 않습니다.

### ② 학습 파이프라인 (라벨 v2)

```mermaid
flowchart LR
    DATA[("AI Hub 119 신고 데이터<br/>Train 29,200 · Val 3,640 통화")]

    subgraph S1["① 채점 기준 (09)"]
        direction TB
        GOLD["Val 증상마다 50칸 추출<br/>Claude 판정 + 팀원 검수"]
        GA["Gold A 200칸<br/>규칙·모델 고르기용"]
        GB["Gold B 200칸<br/>최종 채점 전용 🔒"]
        GOLD --> GA
        GOLD --> GB
    end

    subgraph S2["② 라벨 고치기 (10 · 11)"]
        direction TB
        PICK["판정 모델 비교 (Gold A)<br/>Qwen3-14B 0.895 · 8B 0.880<br/>Kanana 0.790"]
        JUDGE["Qwen3-14B가 Train 칸마다<br/>'신고자가 말했나?' 판정"]
        RULE["RuleV2<br/>확률 ≥ 0.9만 수정 · 애매하면 마스크<br/>열상 안전장치 · 전신쇠약 유지"]
        PICK --> JUDGE --> RULE
    end

    subgraph S3["③ 학습 (12)"]
        direction TB
        TA["확정 모델<br/>고친 라벨 (라벨 v2)"]
        TB2["추정 모델<br/>원래 라벨"]
    end

    EVAL["④ 최종 채점 (scripts)<br/>Gold B 가중 Macro F1<br/>paired bootstrap 2,000회"]

    DATA --> S1
    S1 --> S2
    S2 --> S3
    S3 --> EVAL

    classDef lock fill:#FDECEE,stroke:#D62839,color:#1F2937
    classDef ours fill:#14213D,stroke:#14213D,color:#FFFFFF
    class GB lock
    class TA,TB2 ours
```

- Gold A는 판정 모델과 수정 규칙을 고를 때만 보고, Gold B는 ④에서 한 번만 엽니다.
- 추정 모델은 ②를 거치지 않고 원래 라벨 그대로 학습합니다.

### ③ 증상 분류 모델 구조 (`src/model.py`의 `ChunkMaxClassifier`)

```mermaid
flowchart LR
    IN["통화 녹취록<br/>발화를 [SEP]으로 연결"] --> CH["토큰화 후 조각 나누기<br/>512토큰 · 128토큰 겹침<br/>조각 N개"]
    CH --> ENC["KoELECTRA-base 인코더<br/>12층 · 768차원 · 1.1억 파라미터<br/>전체 층 파인튜닝"]
    ENC --> CLS["조각마다 [CLS] 벡터<br/>N × 768"]
    CLS --> HEAD["Dropout 0.1<br/>Linear 768 → 8<br/>N × 8"]
    HEAD --> MAX["같은 통화 조각끼리<br/>증상별 최댓값<br/>1 × 8"]
    MAX --> SIG["sigmoid<br/>≥ 0.5 이면 증상 있음"]
    SIG --> OUT["증상 8개<br/>고열 · 구토·오심 · 두통 · 복통<br/>어지러움 · 열상 · 전신쇠약 · 호흡곤란"]

    LOSS["학습: BCE with logits<br/>pos_weight = (음성/양성)^0.75<br/>애매한 칸은 손실에서 제외"] -.-> HEAD

    classDef core fill:#14213D,stroke:#14213D,color:#FFFFFF
    class ENC core
```

증상 이야기가 통화 어디에 나오든 그 조각의 점수가 통화 점수를 끌어올리도록 최댓값으로 합칩니다.

## 1. 왜 라벨부터 고쳤나

처음 모델(증상 9개, Macro F1 0.637)이 틀린 Val 칸을 통화와 하나씩 대조했습니다.

- 모델이 "없음", 라벨이 "있음"인 1,521칸 중 **91.7%는 통화에 그 증상 이야기가 없었습니다.**
- 모델이 "있음", 라벨이 "없음"인 2,500칸 중 **29.7%는 신고자가 실제로 말한 증상이었습니다** (라벨 누락).
- 구토와 오심은 거의 항상 같이 붙어 있어 하나로 합쳤습니다 (9개 → 8개).

라벨러가 음성이나 현장 정보를 보고 붙였을 수 있으므로, 통화로 확인되지 않는 라벨을 "틀렸다"고 단정하지 않습니다. 대신 목적에 따라 두 모델로 나눴습니다.

| 모델 | 학습 라벨 | 서비스에서의 역할 | 파일 (저장소 밖) |
|---|---|---|---|
| **확정 모델** | 고친 라벨 (라벨 v2) | 신고자가 **말한** 증상을 화면에 표시 | `A_label_v2.pt` |
| **추정 모델** | 원래 라벨 | 말하지 않았지만 있을 법한 증상을 "확인하세요" 조언으로 제시 | `B_original.pt` |

## 2. 공정한 채점 기준: Gold Val

원래 라벨로 채점하면 라벨 오류 때문에 점수가 왜곡됩니다. 그래서 **결과를 보기 전에** 규칙을 정해 둔 정답셋을 따로 만들었습니다 (`docs/계획_판단규칙_v2.md`).

- Val에서 증상마다 50칸씩 층화 무작위 추출 → 400칸 (seed 20261116, `src/gold.py`)
- Claude가 "신고자가 이 증상을 말했나"를 판정하고, 팀원이 100칸을 직접 검수
- **Gold A 200칸:** 라벨 수정 규칙과 판정 모델을 고를 때만 사용 (연습용)
- **Gold B 200칸:** 규칙과 모델을 모두 정할 때까지 열지 않고 최종 보고에 한 번만 사용 (시험용). 유효 199칸 중 51칸이 사람 판정
- Gold로 잰 원래 라벨 오류율: 증상별 5.0~24.2% (`results/09_원래라벨_오류율.csv`)

## 3. 라벨 수정 (라벨 v2)

1. **판정 모델 고르기 (10):** Gold A에서 3개 비교. Qwen3-14B 0.895, Qwen3-8B 0.880, Kanana-1.5-8B 0.790 (기존 지시문 기준 정확도, `results/10_판정모델_비교.csv`)
2. **칸마다 판정 (11):** Qwen3-14B가 Train 전체 칸을 호소 / 대원이 묻기만 함 / 언급 없음 / 부정 중에서 고릅니다. 우리 모델의 예측은 보여 주지 않습니다. 개인정보 때문에 로컬 GPU에서 실행합니다.
3. **규칙 적용 (`config.RuleV2`, `cleaning.decide_actions_v2`):**
   - 확률 0.9 이상일 때만 고치고, 0.5~0.9 사이 애매한 칸은 그 칸만 손실에서 뺍니다 (마스크).
   - 삭제(있음→없음): 전신쇠약을 뺀 7개 증상
   - 추가(없음→있음): 고열, 구토·오심, 어지러움 (Gold A 정밀도 85% 이상인 증상만)
   - **열상 안전장치:** 판정 모델이 열상을 지나치게 '없음'으로 봐서, 피·찢어짐을 말한 통화는 열상 라벨을 유지 (`context_rules.laceration_guard`, Train 1,056칸)
   - **전신쇠약은 고치지 않음:** Gold A에 확인할 칸이 2칸뿐(기준 5칸 이상)이고, 8개를 전부 고친 실험(06)에서 F1이 0.58 → 0.44로 떨어짐

![라벨 수정 분포](docs/figures/07_라벨수정_분포.png)

## 4. 학습

| 항목 | 값 |
|---|---|
| 입력 | 발화를 `[SEP]`으로 이은 텍스트, 512토큰 조각, 겹침 128 |
| 구조 | KoELECTRA-base (12층, 약 1.1억 파라미터) → 조각별 [CLS] → Linear 768→8 → 증상별 조각 최댓값 → sigmoid |
| 미세조정 범위 | 전체 층 (고정한 층 없음, `src/trainer.py`) |
| 손실 | BCE with logits, pos_weight = (음성/양성)^0.75, 뺀 칸은 마스크 |
| 최적화 | AdamW lr 3e-5, weight decay 0.01, warmup 10% 후 선형 감소, 3 에폭, 배치당 통화 8개, gradient clip 1.0, seed 42, AMP, Colab A100 |
| 기준값 | 0.5 (모든 증상) |

## 5. 결과

### 확정 과제: 신고자가 말한 증상 (Gold B, 최종)

| 방식 | 가중 Macro F1 | 95% 구간 |
|---|---|---|
| 원래 라벨로 학습 (추정 모델) | 0.601 | 0.531~0.749 |
| 3개 증상만 고쳐 학습 (07) | 0.786 | 0.708~0.872 |
| LLM 그대로 (qwen3.5:4b, 학습 없음) | 0.758 | 0.671~0.850 |
| **확정 모델 (라벨 v2)** | **0.829** | **0.760~0.901** |

- 확정 − 원래 라벨 = **+0.228** (95% 구간 +0.086~+0.296, 층 안 paired bootstrap 2,000회) → 구간이 전부 양수라 더 낫다고 판단
- 확정 − 3개 수정 = +0.042 (−0.024~+0.106) → **차이를 확인하지 못함** (표본 200칸의 한계)
- 증상별: 호흡곤란 1.00, 복통 0.97, 구토·오심 0.95, 어지러움 0.92, 열상 0.87, 두통 0.84, 고열 0.82, **전신쇠약 0.27**
- 근거: `results/13_점수_GoldB_*.csv`, `results/14_비교_확정_GoldB*.csv`

### 추정 과제: 원래 라벨 기준 (Val 무작위 300건)

| 방식 | Macro F1 | 통화에 단어가 없는 정답을 맞힌 비율 |
|---|---|---|
| 키워드 규칙 | 0.539 | 0% |
| LLM 그대로 (qwen3.5:4b) | 0.598 | 32% |
| **추정 모델** | **0.683** | **49%** |

추정 모델 − LLM = +0.085 (95% 구간 +0.047~+0.123). 근거: `results/14_비교_LLM추정_*.csv`

### 개선 과정과 다른 기준 점수

| 모델 | 원래 라벨 Val | Gold A (가중) | Gold B (가중) |
|---|---|---|---|
| 원래 라벨 학습 | 0.671 | 0.805 | 0.601 |
| 3개 수정 (07) | 0.663 | 0.846 | 0.786 |
| 라벨 v2 (최종) | 0.652 | 0.883 | 0.829 |

- 원래 라벨 기준으로는 라벨 v2가 오히려 낮습니다. 원래 라벨에 '말하지 않은 증상'이 많기 때문이며, 그래서 서비스에서는 두 모델을 목적에 따라 나눠 씁니다.
- Gold A 점수(0.883)는 규칙을 고를 때 쓴 정답이라 유리합니다. 대표 점수는 Gold B입니다.

## 6. 한계

- **전신쇠약 0.27:** 라벨을 고치지 못한 유일한 증상입니다. 판정 근거가 될 정답 칸을 늘려야 합니다.
- **표본 크기:** Gold B는 증상당 25칸이라 증상별 점수는 흔들립니다. 비슷한 모델끼리의 차이는 판단하지 못했습니다.
- **정답 판정:** Gold는 Claude 판정에 사람 검수를 더한 것이며, 처음부터 사람이 판정한 정답이 아닙니다.
- **정답 대본 기준:** 위 점수는 사람이 받아 적은 녹취록 입력 기준입니다. 서비스의 음성 인식(STT) 입력에서는 전사 오류 때문에 낮아집니다. 배포 사이트 29통화에서 말한 증상의 64%를 찾았습니다(백엔드 QA).
- **범위:** 서울 구급 2022년 통화, 증상 46종 중 8개만 다룹니다. 부정 답변("~는 없어요")을 따로 처리하지 않습니다.

## 7. 화자 분류 모델 (Wav2Vec 2.0)

증상 모델과 조언 LLM이 "누가 말했는지"를 알 수 있도록, 발화 구간마다 119 대원 / 신고자를 고릅니다. 자세한 내용은 [`speaker/README.md`](speaker/README.md).

```mermaid
flowchart LR
    W["발화 구간<br/>16kHz · 최대 4초"] --> CNN["CNN 특징 추출기<br/>❄ 동결"]
    CNN --> PROJ["Feature Projection<br/>🔥 학습"]
    PROJ --> L18["Transformer 1~8층<br/>❄ 동결"]
    L18 --> L912["Transformer 9~12층<br/>🔥 학습"]
    L912 --> POOL["마스크 평균 풀링<br/>(B, 768)"]
    POOL --> HEAD["768→256→2<br/>🔥 학습"]
    HEAD --> OUT["대원 / 신고자"]

    classDef frozen fill:#EEF1F6,stroke:#9AA3B2,color:#1F2937
    classDef train fill:#14213D,stroke:#14213D,color:#FFFFFF
    class CNN,L18 frozen
    class PROJ,L912,HEAD train
```

| 모델 | Val 정확도 | F1 | A100 학습 |
|---|---|---|---|
| **Wav2Vec 2.0 (선정)** | **91.66%** | 0.9165 (Macro) | 2시간 50분 |
| ResNet18 + Log-Mel | 90.65% | 0.9126 (신고자) | 1시간 45분 |
| MFCC 통계 + MLP | 85.46% | 0.8532 (Macro) | 약 25분 |

- **왜 위 4층만 학습했나:** 9,457만 파라미터 중 2,894만(30.6%)만 학습해 시간과 메모리를 줄이고, 아래층의 일반 음향 표현은 그대로 둡니다. 새로 만든 분류기에는 더 큰 학습률(5e-4, 백본 1e-4)을 줍니다.
- **학습 곡선:** Val 정확도 0.904 → 0.912 → 0.917, Val loss도 계속 감소 (`results/S1_화자모델_학습로그.csv`).
- **한계:** 영어 음성으로 사전학습한 모델이며 다국어 모델(XLS-R 등)과 비교하지 않았습니다. 서비스에서는 VAD가 자른 구간을 쓰므로 배포 사이트 20통화의 신고자 구간 정답률은 69%로 낮아집니다.

## 폴더 구조

```
src/          기능별 코드. 숫자·경로는 config.py에서만 바꿉니다.
  config.py         경로, 증상, 학습 설정, 라벨 v2 규칙(RuleV2), 열상 안전장치 단어
  data.py text.py   데이터 읽기, 발화 → 모델 입력
  judge_prompt.py judge_llm.py   LLM 판정 지시문과 실행
  cells.py cleaning.py           칸 단위 표, 라벨 수정 규칙 (decide_actions_v2)
  context_rules.py               열상 안전장치 등 맥락 규칙
  gold.py                        Gold Val 표본 추출·판정·검수
  model.py trainer.py            KoELECTRA 분류기, 학습 루프
  metrics.py evaluate.py valfix.py infer.py   채점, 비교, 예측
notebooks/    00 → 12 순서대로 실행 (Colab)
  00 준비 확인 · 01~02 Qwen3-8B 판정 · 03 라벨 수정 · 04 학습 · 05 시연
  06 8개 전부 수정 · 07 3개만 수정 · 08 기준값 조정
  09 Gold Val 만들기 · 10 판정 모델 비교 · 11 Qwen3-14B Train 판정 · 12 라벨 v2 학습·채점
scripts/      최종 채점과 비교 (로컬 실행, 결과 13·14)
  goldb_채점.py · llm_confirm.py · llm_estimate.py · score_confirm.py · score_llm.py · speed_backend.py
results/      점수표·분포표. 앞 번호 = 만든 노트북·단계, S = 화자 모델 (통화 원문 없음)
docs/         미리 정한 판단 규칙(v1, v2), 그래프(figures/)
serving/      백엔드 연결용 분류기 예시 (기준값 0.5)
speaker/      화자 분류 모델 (Wav2Vec 2.0): model.py · inference.py · 학습 노트북
```

## 재현

```bash
pip install -r requirements.txt
```

1. AI Hub에서 데이터를 받아 `data_in/labels_df.pkl`을 만듭니다 (이용 조건상 저장소에 없음).
2. Colab: 노트북 첫 셀이 Drive를 연결하고 `SYMPTOM_FINAL_ROOT`를 프로젝트 폴더로 정합니다. 내 PC에서는 환경변수 `SYMPTOM_FINAL_ROOT`를 정하고 `drive.mount` 줄은 건너뜁니다.
3. 노트북을 번호 순서대로 실행합니다. A100 기준 Qwen3-14B Train 판정은 수 시간, 모델 학습은 하나에 약 40분입니다.
4. 최종 채점: `python scripts/goldb_채점.py <프로젝트 폴더> <출력 폴더>`
5. LLM 비교(`scripts/llm_*.py`)는 로컬 Ollama(127.0.0.1)를 씁니다. 결과 파일에는 통화 원문을 넣지 않습니다.
6. Gold 판정(`09`, `src/gold.py`)은 Anthropic API를 씁니다. 키는 환경변수나 `~/.config/anthropic/api_key`에서 읽으며 저장소에 넣지 않습니다.

## 서비스 연결

백엔드 `app/models/koelectra.py`가 확정 모델(`SYMPTOM_MODEL_PATH`)과 추정 모델(`SYMPTOM_ESTIMATOR_MODEL_PATH`)을 불러옵니다. 구조와 입력 방식은 이 저장소의 학습 코드와 같고, 기준값은 0.5입니다. `serving/symptom_model.py`는 같은 방식을 이 저장소 안에서 시험해 보는 예시입니다.

화자 분류는 백엔드 `app/models/wav2vec2_speakers.py`(`SPEAKER_MODEL_PATH`)가 `speaker/model.py`와 같은 구조로 가중치를 불러옵니다.

## 모델 가중치와 데이터

- 가중치(`A_label_v2.pt`, `B_original.pt` 각 약 450MB, 화자 모델 `.pth`)는 용량 때문에 GitHub에 올리지 않습니다.
- AI Hub 원본과 그 데이터에서 만든 파일(라벨 표, 판정 결과, Gold 표, 검수 파일, 예측 확률)은 이용 조건 때문에 넣지 않습니다. `results/`에는 집계된 숫자만 있습니다.

## 참고문헌

- Baevski et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations. *NeurIPS*.
- Clark et al. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. *ICLR*.
- Northcutt, Jiang, Chuang (2021). Confident Learning: Estimating Uncertainty in Dataset Labels. *JAIR* 70.
- Northcutt, Athalye, Mueller (2021). Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks. *NeurIPS Datasets and Benchmarks*.
- Gilardi, Alizadeh, Kubli (2023). ChatGPT outperforms crowd workers for text-annotation tasks. *PNAS* 120(30).
- Song et al. (2022). Learning From Noisy Labels With Deep Neural Networks: A Survey. *IEEE TNNLS*.
