# CNN — 30초 S 규칙 라벨 적용 (독립 비교 모델)

* 작업 브랜치: `feat/v2-cnn-modeling`, PR base: `research-v2`.
* **이번 패키지는 30초 기준 라벨로 CNN을 재학습하기 위한 실행 코드**다. 앞서 보고한 기존 전곡-S CNN Validation 수치(70.9%)나 checkpoint는 이 버전의 결과가 아니다. **새 30초 S 라벨로 실제 CNN 재학습과 Validation 평가를 완료했다.** Train 782곡, Validation 117곡, 최적 epoch 14, Accuracy 0.6838, Macro F1 0.6699이며 독립 Test는 평가하지 않았다.
* 기존 CNN 모델 구조 (`BeginnerCNN_16_32_64_s2`), log-mel 방식 (`1×128×1288`) 및 아티스트 고정 분할은 유지한다. `label_from_s_rule.py`(옛 전곡 라벨 생성)는 30초 모델 실행 경로에서 제거했다.
* 정답: `clip30` S 규칙 (`three_feature_equalweight_ecdf_clip30_v1`), `beginner_binary`: O=1, X=0. 보류는 제외. **RF/XGB 출력은 CNN 학습 라벨에 사용하지 않는다.**
* 30초 팀 내부 입력의 901곡 중 O 308, X 591, 보류 2 (학습 가능 899). 분할별 집계는 실행 시 확인하며, Test를 추가 생성하지 않는다.
* S 기준 자체도 음향 규칙의 대리 라벨이며 실제 안무 난이도 정답이 아니다.

## 실행 순서 (저장소 루트 기준)

기존 EDA 원본 입력의 `splits.csv`·`track_metadata.csv`, 팀 내부 30초 S 결과 `labels_901.csv`와 실제 FMA Medium MP3가 필요하다. 원음, 라벨, `.pt`는 공개 Git에 올리지 않는다. 모든 출력은 `.gitignore` 대상 `local_only/` 등에 둔다.

```bash
python 02_modeling/cnn/adopt_clip30_labels.py --labels local_only/clip30/labels_901.csv --output local_only/clip30/cnn_labels.csv
python 02_modeling/cnn/fetch_cnn_audio.py --labels local_only/clip30/cnn_labels.csv --metadata local_only/clip30/track_metadata.csv --output-dir local_only/clip30/audio_run
python 02_modeling/cnn/prepare_manifest.py --audio-manifest local_only/clip30/audio_run/audio_manifest.csv --labels local_only/clip30/cnn_labels.csv --splits local_only/clip30/splits.csv --metadata local_only/clip30/track_metadata.csv --output-dir local_only/clip30/manifest_run
python 02_modeling/cnn/extract_spectrograms.py --manifest local_only/clip30/manifest_run/manifest.csv --config 02_modeling/cnn/configs/clip30_development.json --output-dir local_only/clip30/spectrogram_run
python 02_modeling/cnn/train.py --index local_only/clip30/spectrogram_run/index.csv --config 02_modeling/cnn/configs/clip30_development.json --output-dir local_only/clip30/train_run
```

명령의 실제 인자명을 `--help`로 확인하고 실패하면 그 단계에서 중지한다. 원음 수집·해시와 분할의 조건이 맞지 않으면 진행하지 않는다. 새 Validation 지표는 학습 후 생성된 결과를 기준으로 기록한다.

## 검토 및 비교

* 공식 FMA의 같은 30초 음원으로 log-mel 배열을 생성한다. 도표는 시각화용이고 이미지에 글자를 넣어 CNN에 공급하지 않는다.
* `reference_sha256=d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7`로 라벨 버전을 고정한다. 새 곡으로 30초 S 임계값을 다시 맞추지 않는다.
* CNN과 통합 판정기는 **동일 외부 30곡, 동일 평가 정의**를 쓴다. 통합 판정의 '미선별'과 S '보류'를 X로 취급하지 않는다.
* 기존 901곡 개발표본은 FMA 본실험 5,258곡의 독립 Test 전체가 아니다. Validation은 모델 선택에 사용하므로 최종 Test 성능이라고 발표하지 않는다.

기존 스펙트로그램 예시 및 신호 처리 정의는 `docs/SPECTROGRAM_METHOD.md`와 `figures/`를 참고한다. 예시 그림은 기존 버전의 공개 가능한 CC0 원음에서 생성했으며 **새 라벨의 분류 성능 그림은 아니다.**


## 30초 S 라벨 재학습 결과 (2026-12-03)

새 30초 라벨로 CNN 재학습 및 내부 Validation 평가를 완료했다. 집계 결과는 `docs/CLIP30_TRAINING_RESULTS.md`, `docs/clip30_training_summary.json`, 학습 곡선은 `figures/clip30_learning_curve.png`에 기록했다. 기존 전체 음원 S 라벨을 사용한 CNN의 과거 Accuracy 70.9%와 이번 68.4%는 라벨 정의가 달라 직접적인 성능 우열 비교가 불가능하다.

공개하는 `figures/fma_train_logmel_examples.png`는 앞서 검증된 **실제 CC0 FMA 음원에 대한 스펙트로그램 예시**이고, 이 버전의 CNN 분류 성능을 나타내지는 않는다.

이 패키지 최상위 `RUN_ON_MAC.md`와 GitHub에 올리지 않는 `private_inputs/`를 이용하여 재학습한다.
