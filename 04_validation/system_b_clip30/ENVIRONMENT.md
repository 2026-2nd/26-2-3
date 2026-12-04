# System B — 실행 환경 및 재현 기록

## 실제 실행 환경

- Python: 3.12.2
- torch: 2.5.1
- numpy: 2.3.5
- librosa: 0.11.0
- scipy: 1.17.0
- matplotlib: 3.10.8
- soundfile: 0.13.1
- GRU·MLP 학습 및 예측: CPU
- 스펙트로그램 추출: Docker `team3-cnn30-extract-amd64` (`linux/amd64`)
- Docker 내부 의존성 버전은 현재 미확인

## GRU·MLP 실제 학습 실행 명령

기록된 명령에서 개인 PC 절대경로만 `$ROOT`, `$REPO`로 치환함.

```text
../team3_gru_mlp_experiment_20261203/run_experiment.py --repo $ROOT/26-2-3-cnn --index $ROOT/26-2-3-cnn/02_modeling/cnn/local_only/clip30/spectrogram_run_verified/index.csv --cnn-checkpoint $ROOT/26-2-3-cnn/02_modeling/cnn/local_only/clip30/train_run_verified/best.pt --output $ROOT/26-2-3-cnn/02_modeling/cnn/local_only/clip30/gru_mlp_experiment_v1 --device cpu
```

## 61곡 전처리

- 원본 MP3 61곡을 22,050Hz 모노 PCM으로 디코딩
- 시작점: `max(0, floor(D/2)-15)`초
- 최대 30초 선택 후 WAV 저장
- `02_modeling/cnn/extract_spectrograms.py` 사용
- 입력 설정: `02_modeling/cnn/configs/clip30_development.json`
- 결과: 61/61곡 완료, 제외 0곡

## 61곡 동결 예측 실행

```text
python 02_modeling/cnn/predict.py --index 02_modeling/cnn/local_only/clip30/general61_spectrogram_run/index.csv --checkpoint 02_modeling/cnn/local_only/clip30/train_run_verified/best.pt --split external --output-dir 02_modeling/cnn/local_only/clip30/general61_cnn_prediction_v1 --device cpu
python 02_modeling/cnn/local_only/clip30/run_general61_comparison.py
```

- CNN·GRU·MLP 모두 기존 Best checkpoint 사용
- 예측 임계값 0.5 고정
- 재학습·재튜닝 없음
- 실제 음원 및 개별 예측 결과는 로컬에서만 보관

## 재현성 한계

- 실제 실행 명령의 일부 입력 파일 및 모델 가중치는 비공개 자료임
- System A의 61곡 PCM SHA-256 대조는 아직 미완료
- 모델 예측과 사람의 춤 난이도 일치 여부는 검증되지 않음
