# System B — 모델 학습 및 검증 기록

## 공통 실험 조건

- Train: 782곡
- Validation: 117곡
- 라벨 버전: `beginner_binary_clip30_v1`
- 참조 SHA-256: `d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7`
- 개발 Index SHA-256: `30c899a8e7cb8d3bf8e3611124bd870d32b2372c290d6888721809c31482b6ad`
- 기존 아티스트 단위 고정 분할 사용
- 입력: 30초 log-mel, 128×1288
- Mel별 정규화: Train 데이터만 사용
- Seed 42, Adam, LR 0.001, batch size 16
- Weighted BCE, 최대 30 epoch, patience 5
- 선택 기준: Validation Macro F1, 동점 시 Validation loss
- 고정 판정 임계값: 0.5
- GRU: 양방향 1계층, hidden 48, 81개 시간 단계, 파라미터 54,401개
- MLP: Mel별 평균·표준편차 256차원, Dense 256→64→32→1, 파라미터 18,561개

## Validation 결과

| 모델 | Best epoch | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| CNN | 14 | 0.6838 | 0.6693 | 0.6699 |
| GRU | 13 | 0.6838 | 0.6833 | 0.6777 |
| MLP | 10 | 0.6325 | 0.6264 | 0.6236 |

## 동결 체크포인트 SHA-256

- CNN: `1730a962e7c3095bd5effc3a19562351432f57b027d888249561490e16dc37d9`
- GRU: `256a0f7954bbbbd82d5679de9012ed954b249d1544e11e9abec02807c4133ef9`
- MLP: `54275209e8826d238af02f3615dd1c081b0a39ff6323831c65adbc2e06796ecc`

## 실행 코드

- CNN: `02_modeling/cnn/model.py`, `train.py`
- GRU·MLP: `repro/run_experiment.py`

## 해석 및 제한

- S 규칙 의사 라벨에 대한 개발 Validation 결과이다.
- 실제 춤 난이도 정답을 학습하거나 검증한 것이 아니다.
- 독립 Test 평가는 수행하지 않았다.
- 이번 문서 작성 과정에서 재학습하지 않았다.
