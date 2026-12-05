"""
Mission 2: 발화 구간별 화자(0/1) 추론 스크립트 (제출용)

[실행 방법]
    python inference.py \
        --audio_dir {wav 폴더} \
        --label_dir {json 폴더} \
        --ckpt_path {학습된 .pth 가중치 경로} \
        --output {결과 CSV 경로} \
        [--batch_size 8]
    (Windows / VS Code 터미널에서는 위 명령을 한 줄로 이어서 입력)

[출력] CSV 4열: audio file name, startAt, endAt, speaker
    - audio file name: 입력 wav 파일 이름
    - startAt / endAt: JSON에 기록된 발화 구간의 원래 시간(ms)
    - speaker: 예측된 화자 (0 또는 1)

[방법] Wav2Vec2 기반 음성 분류 모델
    JSON에 기록된 발화 구간(최대 4초)을 16kHz로 잘라 Wav2Vec2 인코더에 통과시킨 뒤
    분류 헤드로 화자 0/1을 예측한다. (정답 speaker 값은 입력으로 사용하지 않음)

[필요 파일] 같은 폴더에 아래 2개가 있어야 한다.
    inference.py (이 파일) / model.py (모델 구조 코드)

[실행 환경] GPU(CUDA)가 있으면 자동으로 GPU(FP16)를 사용하고, 없으면 CPU로 동작한다 (CPU는 느림).
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from tqdm.auto import tqdm
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

from model import Wav2Vec2SpeakerClassifier


# 1. 전처리 하이퍼파라미터 및 대회 규격 설정
TARGET_SR = 16000
MAX_SAMPLES = TARGET_SR * 4
CSV_COLUMNS = ["audio file name", "startAt", "endAt", "speaker"]


# 체크포인트만으로 모델 복원 (사전학습 파일 다운로드 불필요)
class InferenceSpeakerClassifier(Wav2Vec2SpeakerClassifier):
    def __init__(self):
        nn.Module.__init__(self)

        # facebook/wav2vec2-base의 네트워크 구조
        config = Wav2Vec2Config(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            conv_dim=(512, 512, 512, 512, 512, 512, 512),
            conv_stride=(5, 2, 2, 2, 2, 2, 2),
            conv_kernel=(10, 3, 3, 3, 3, 2, 2),
            conv_bias=False,
            feat_extract_norm="group",
            feat_extract_activation="gelu",
            do_stable_layer_norm=False,
            num_conv_pos_embeddings=128,
            num_conv_pos_embedding_groups=16,
            apply_spec_augment=True,
            mask_time_prob=0.0,
            mask_feature_prob=0.1,
        )
        self.wav2vec2 = Wav2Vec2Model(config)

        # 학습 모델과 동일한 이진 분류 헤드
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2),
        )


# 2. 체크포인트 로드 함수
def load_model(ckpt_path, device):
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"체크포인트를 읽을 수 없습니다: {ckpt_path} ({exc})") from exc

    # 순수 state_dict 및 일반적인 래핑 형식 지원
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError("체크포인트에 모델 state_dict가 없습니다.")

    # DataParallel 저장 형식의 접두어 제거
    if all(isinstance(k, str) and k.startswith("module.") for k in checkpoint):
        checkpoint = {k[len("module."):]: v for k, v in checkpoint.items()}

    model = InferenceSpeakerClassifier()

    # PyTorch/Transformers 버전별 weight_norm 가중치 키 호환
    expected_keys = set(model.state_dict())
    old_prefix = "wav2vec2.encoder.pos_conv_embed.conv."
    for old_suffix, new_suffix in (
        ("weight_g", "parametrizations.weight.original0"),
        ("weight_v", "parametrizations.weight.original1"),
    ):
        old_key, new_key = old_prefix + old_suffix, old_prefix + new_suffix
        if old_key in checkpoint and new_key in expected_keys and old_key not in expected_keys:
            checkpoint[new_key] = checkpoint.pop(old_key)
        elif new_key in checkpoint and old_key in expected_keys and new_key not in expected_keys:
            checkpoint[old_key] = checkpoint.pop(new_key)

    try:
        model.load_state_dict(checkpoint, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "체크포인트와 학습 모델 구조가 일치하지 않습니다. "
            "제공된 Wav2Vec2 분류 모델의 .pth를 확인하세요.\n" + str(exc)
        ) from exc
    return model.to(device).eval()


# 3. 데이터 쌍 매칭
def collect_pairs(audio_dir, label_dir):
    wav_files = sorted(
        (p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav"),
        key=lambda p: str(p).lower(),
    )
    json_files = sorted(
        (p for p in label_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".json"),
        key=lambda p: str(p).lower(),
    )
    if not wav_files:
        raise ValueError(f"WAV 파일이 없습니다: {audio_dir}")
    if not json_files:
        raise ValueError(f"JSON 파일이 없습니다: {label_dir}")

    # 같은 상대 경로 우선, 파일명 일치 시 보조 매칭
    by_relative = {p.relative_to(audio_dir).with_suffix("").as_posix().casefold(): p for p in wav_files}
    by_name = {}
    for wav_path in wav_files:
        by_name.setdefault(wav_path.stem.casefold(), []).append(wav_path)

    pairs = []
    for json_path in json_files:
        rel_key = json_path.relative_to(label_dir).with_suffix("").as_posix().casefold()
        wav_path = by_relative.get(rel_key)
        if wav_path is None:
            candidates = by_name.get(json_path.stem.casefold(), [])
            if len(candidates) == 1:
                wav_path = candidates[0]
            elif len(candidates) > 1:
                raise ValueError(f"같은 이름의 WAV가 여러 개입니다: {json_path.name}")
        if wav_path is None:
            raise FileNotFoundError(f"JSON에 대응하는 WAV가 없습니다: {json_path}")
        pairs.append((wav_path, json_path))
    return pairs


# 4. 오디오/구간 전처리 (학습 코드와 100% 동일)
def read_utterances(json_path):
    """JSON의 원래 밀리초 구간 유지"""
    with json_path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("utterances"), list):
        raise ValueError(f"JSON에 utterances 배열이 없습니다: {json_path}")

    result = []
    for index, utterance in enumerate(data["utterances"]):
        try:
            start_raw = utterance["startAt"]
            end_raw = utterance["endAt"]
            start_ms, end_ms = float(start_raw), float(end_raw)
            if not np.isfinite(start_ms) or not np.isfinite(end_ms) or end_ms <= start_ms:
                raise ValueError("시간 범위 오류")
            result.append((start_raw, end_raw, start_ms / 1000.0, end_ms / 1000.0))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"유효하지 않은 발화 시간: {json_path}, utterances[{index}]") from exc
    return result


def load_segment(wav_file, start_s, end_s):
    """구간 음성 추출 · 16 kHz 변환 · 최대 4초"""
    sr = wav_file.samplerate
    start_frame = max(0, int(start_s * sr))
    end_frame = min(wav_file.frames, max(start_frame + 1, int(end_s * sr)))

    wav_file.seek(min(start_frame, wav_file.frames))
    audio = wav_file.read(max(0, end_frame - start_frame), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    # 학습 데이터셋과 동일한 torchaudio 리샘플링
    if sr != TARGET_SR and audio.size > 0:
        audio = torchaudio.functional.resample(
            torch.from_numpy(audio), sr, TARGET_SR
        ).numpy()
    audio = np.asarray(audio, dtype=np.float32)[:MAX_SAMPLES]

    # 무음·극단적으로 짧은 구간 보정
    if audio.size == 0:
        audio = np.zeros(int(TARGET_SR * 0.1), dtype=np.float32)
    elif audio.size < 400:
        audio = np.pad(audio, (0, 400 - audio.size))
    return audio


def make_feature_extractor():
    """학습과 동일한 특징 정규화 · 패딩 · 마스크"""
    return Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=TARGET_SR,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=False,
    )


def predict_batch(audios, model, processor, device):
    """배치별 화자 분류"""
    inputs = processor(
        audios,
        sampling_rate=TARGET_SR,
        padding=True,
        truncation=True,
        max_length=MAX_SAMPLES,
        return_attention_mask=True,
        return_tensors="pt",
    )
    x = inputs.input_values.to(device)
    mask = inputs.attention_mask.to(device)

    with torch.inference_mode():
        # 학습 검증 단계와 동일하게 GPU에서 FP16 사용
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x, attention_mask=mask)
    return logits.argmax(dim=1).cpu().tolist()


# 5. 일괄 추론 및 CSV 생성 파이프라인
def run(args):
    audio_dir = Path(args.audio_dir).expanduser().resolve()
    label_dir = Path(args.label_dir).expanduser().resolve()
    ckpt_path = Path(args.ckpt_path).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    for folder in (audio_dir, label_dir):
        if not folder.is_dir():
            raise NotADirectoryError(f"입력 폴더를 찾을 수 없습니다: {folder}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"체크포인트 파일이 없습니다: {ckpt_path}")
    if args.batch_size <= 0:
        raise ValueError("--batch_size는 1 이상이어야 합니다.")

    pairs = collect_pairs(audio_dir, label_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | WAV/JSON: {len(pairs)}쌍", flush=True)

    # 인터넷 연결 없이 전체 checkpoint만 사용
    model = load_model(ckpt_path, device)
    processor = make_feature_extractor()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".tmp")
    total = 0

    try:
        with temp_path.open("w", newline="", encoding="utf-8-sig") as out_file:
            writer = csv.writer(out_file)
            writer.writerow(CSV_COLUMNS)

            # JSON의 발화 시간만 사용 (정답 speaker 값은 사용하지 않음)
            for wav_path, json_path in tqdm(pairs, desc="Mission 2 추론", unit="file"):
                utterances = read_utterances(json_path)
                with sf.SoundFile(str(wav_path)) as wav_file:
                    for offset in range(0, len(utterances), args.batch_size):
                        chunk = utterances[offset:offset + args.batch_size]
                        audios = [
                            load_segment(wav_file, start_s, end_s)
                            for _, _, start_s, end_s in chunk
                        ]
                        preds = predict_batch(audios, model, processor, device)
                        if len(preds) != len(chunk):
                            raise RuntimeError("배치별 예측 개수가 발화 개수와 다릅니다.")

                        # 지정된 열 순서 · 원래 시간값 보존
                        for (start_ms, end_ms, _, _), speaker in zip(chunk, preds):
                            writer.writerow((wav_path.name, start_ms, end_ms, int(speaker)))
                            total += 1
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    print(f"추론 완료: {total}개 발화 결과 저장 → {output_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Mission 2 발화별 화자 추론")
    parser.add_argument("--audio_dir", required=True, help="WAV 파일 폴더 경로")
    parser.add_argument("--label_dir", required=True, help="JSON 파일 폴더 경로 (구간 정보만 사용)")
    parser.add_argument("--ckpt_path", required=True, help="학습된 .pth 가중치 경로")
    parser.add_argument("--output", required=True, help="출력 CSV 경로 (./outputs/mission2.csv)")
    parser.add_argument("--batch_size", type=int, default=8, help="추론 배치 크기 (기본: 8)")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
