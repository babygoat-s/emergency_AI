# 라이브러리 로드
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model

# 화자 분류 모델 정의
class Wav2Vec2SpeakerClassifier(nn.Module):
    def __init__(self, train_last_n_layers=4):
        super().__init__()

        # 사전학습 모델 로드
        self.wav2vec2 = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        # SpecAugment 비활성화
        self.wav2vec2.config.apply_spec_augment = False
        self.wav2vec2.config.mask_time_prob = 0.0
        self.wav2vec2.config.mask_feature_prob = 0.0

        # 특징 추출기 동결
        self.wav2vec2.feature_extractor._freeze_parameters()

        # 인코더 전체 동결
        for param in self.wav2vec2.encoder.parameters():
            param.requires_grad = False

        # 마지막 N개 레이어 학습
        for layer in self.wav2vec2.encoder.layers[-train_last_n_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

        # 은닉 특징 차원 확인
        hidden_size = self.wav2vec2.config.hidden_size

        # 이진 분류기 구성
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 2)
        )

    # 순전파 정의
    def forward(self, input_values, attention_mask=None):
        # 음성 특징 추출
        outputs = self.wav2vec2(
            input_values=input_values,
            attention_mask=attention_mask
        )

        # 최종 은닉 상태 추출
        hidden = outputs.last_hidden_state

        # 패딩 마스크 적용
        if attention_mask is not None:
            # 프레임 단위 마스크 변환
            feature_mask = self.wav2vec2._get_feature_vector_attention_mask(
                hidden.shape[1],
                attention_mask
            )
            # 유효 프레임 평균 풀링
            feature_mask = feature_mask.unsqueeze(-1).to(hidden.dtype)
            hidden = hidden * feature_mask
            pooled = hidden.sum(dim=1) / feature_mask.sum(dim=1).clamp(min=1.0)
        else:
            # 전체 프레임 평균 풀링
            pooled = hidden.mean(dim=1)

        # 화자 분류 결과 반환
        return self.classifier(pooled)
