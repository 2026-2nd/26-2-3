# 고정 S 계산·초급 O/X 실행 안내

## 목적과 범위

기존 특성 추출기에서 만든 전체 음원 3특성 CSV와 RF·XGBoost의 기존 회귀 예측 CSV를 연결하여, 기존 S 규칙을 실제로 실행한다. 새 모델을 학습하거나 기존 모델을 불러와 추론하지 않는다.

이 출력은 음향 대리 지표에 기반한 규칙 라벨이다. 사람의 실제 춤 난이도 정답 또는 CNN·RF·XGBoost 분류 성능이 아니다. 수식·동일 가중치·고정 참조 801곡·초급 경계는 기존 명세를 유지한다.

## 환경

계산 실행기와 계산 단위 테스트는 **Python 3.9 이상 표준 라이브러리만** 사용한다. NumPy·pandas·librosa 설치가 필요하지 않다. 원음에서 특성을 새로 추출하려면 기존 `requirements-extraction.txt`의 별도 Python 3.12 환경과 FFmpeg가 필요하다.

## 입력 파일

| 입력 | 필요한 내용 |
|---|---|
| `--predictions` | `track_id`, `pred_RandomForest`, `pred_XGBoost`; 그 밖의 원래 열도 보존 |
| `--features` | `track_id`, `tempo_bpm`, `pulse_clarity`, `onbeat_support_deficit` |
| 특성 품질·프로토콜 | 행의 `status=ok`, `grid_status=ok`, `feature_protocol=legacy_full_audio`가 있어야 라벨 부여 |
| `--reference` | 고정 원본 `reference_801.csv`, 정확히 801행 및 원본 SHA-256 |
| 기준 설정 | 기본값은 실행 코드 옆 `specification/rule_config.json`; 이전 원본 바이트와 해시 검증 |

팀원 회귀 코드가 만드는 입력 예시는 `results/modeling_rf_xgb_fixed050_v1/all_predictions_oof.csv`다. 이 파일의 실제 곡별 값은 이번 패키지에 포함하지 않는다. 저장된 예측 파일을 공급하면 되며 이 추가 작업 때문에 회귀 모델을 다시 학습할 필요는 없다.

`grid_status` 등이 없는 과거 특성표에 임의로 `ok`를 넣지 않는다. `beat_clarity`를 `pulse_clarity`로, `detected_bpm`을 `tempo_bpm`으로 바꾸어 넣지 않는다. 기존 30초 특성을 전체 음원 기준의 동일 지표라고 가정하지 않는다. 기존 추출기가 97개 검출 박 등 품질 조건으로 보류한 곡은 이 코드에서도 보류된다.

원본 참조 CSV의 SHA-256은 `e1f04a0215f04a53518c54d8f53d0d0f8f578330868b62afa79b43c0926dcd01`이다. Excel에서 열고 다시 저장하면 정밀도·인코딩·줄바꿈이 달라져 검증이 실패할 수 있다. 공유한 ZIP 안의 파일을 그대로 복사한다.

## 결합과 처리 순서

1. 입력·출력 경로 및 원본 참조·설정 해시를 확인한다.
2. `track_id` 문자열의 앞뒤 공백과 정수형 표기(`001`, `1.0` 등)를 기존 추출기 방식으로 정규화한다. 정규화 후 중복 ID가 있으면 중단한다.
3. **예측 CSV를 기준으로 왼쪽 결합**한다. 원래 예측 행 수·순서·기존 셀 값은 유지하며, 대응 특성이 없는 행도 삭제하지 않는다. 예측에 없는 추가 특성 행은 사용하지 않고 감사 JSON에 개수를 기록한다.
4. 두 예측값이 유한한지 확인하고 `pred_RandomForest > 0.50 AND pred_XGBoost > 0.50`을 계산한다. 0.50과 같으면 통과가 아니다.
5. 예측 CSV에 `top_both`가 있다면 `true/false/1/0`을 명시적으로 해석하고 위 조건과 대조한다. 잘못된 값이나 불일치는 보류한다. 해당 열이 없으면 두 예측값으로만 판단한다.
6. 선별 통과 곡의 전체 음원 프로토콜·품질 상태·세 특성 유한값을 확인한다.
7. 고정 801곡 ECDF에서 S를 구하고 반올림 전 값으로 이진 라벨을 부여한다.

```text
P_f(x) = 100 * count(reference_801[f] <= x) / 801
S = (P_tempo + 100 - P_pulse + P_deficit) / 3
S <= 40.31072270772645: 초급 / O / 1
S >  40.31072270772645: 초급X / X / 0
```

새 입력 묶음으로 백분위·경계를 다시 계산하지 않고, 별도 BPM 구간이나 새로운 가중치를 넣지 않는다. S의 왼쪽부터 계산하는 순서와 동률 포함 규칙을 보존한다.

## 실행

저장소 루트에서 다음과 같이 실행한다. 각 입력 경로를 실제 로컬 파일에 맞춘다.

```bash
python3 03_classification/difficulty_rules/classify_difficulty.py \
  --features 03_classification/difficulty_rules/local_only/features_run01.csv \
  --predictions results/modeling_rf_xgb_fixed050_v1/all_predictions_oof.csv \
  --reference 03_classification/difficulty_rules/specification/local_only/reference_801.csv \
  --output 03_classification/difficulty_rules/local_only/labels_run01.csv \
  --audit 03_classification/difficulty_rules/local_only/label_audit_run01.json
```

출력 경로는 새 파일이어야 한다. 이미 존재하면 덮어쓰지 않고 중단한다. 재실행할 때는 `run02`처럼 새 출력 이름을 정한다. `--config`를 지정할 수 있지만 기존 설정과 다른 바이트는 허용하지 않는다. 기준 변경은 별도 연구 버전으로 진행해야 한다.

## 결과 열

원래 예측 CSV 열 뒤에 다음 열을 덧붙인다. 원래 `track_id` 표기도 보존한다.

| 열 | 의미 |
|---|---|
| `s_tempo_bpm`, `s_pulse_clarity`, `s_onbeat_support_deficit` | 결합한 S용 특성값 |
| `s_feature_status`, `s_grid_status`, `s_grid_reason`, `s_feature_reason`, `s_feature_protocol` | 특성 추출 상태·품질·프로토콜 |
| `tempo_percentile`, `pulse_clarity_percentile`, `clarity_burden_percentile`, `deficit_percentile` | 고정 참조 백분위 및 `100-P_pulse` |
| `difficulty_score` | 반올림 전 S |
| `difficulty_grade` | `초급` / `초급X` |
| `binary_beginner` | 기존 호환 문자열 `O` / `X` |
| `beginner_binary` | 편의용 숫자 1 / 0; 보류·미선별은 빈칸 |
| `decision_status` | `labeled` / `not_selected` / `hold` |
| `decision_reason` | 적용·미선별·보류의 구체적 사유 |
| `rule_version`, `calibration_version`, `label_version`, `reference_sha256` | 기존 규칙·참조·라벨 버전과 참조 해시 |

`labeled`는 판정 가능 행이고, `not_selected`는 유효한 두 예측값이 1차 조건을 충족하지 않는 행이다. `hold`는 예측 누락, 특성 행 누락, 품질 보류, 프로토콜 불일치 또는 `top_both` 불일치 등의 상태다. 보류·미선별 행의 S·백분위·라벨을 빈칸으로 남긴다. 이 상태들을 초급X나 제3의 난이도 클래스로 바꾸지 않는다.

## 종료 코드와 감사 기록

| 상황 | 종료 코드 | 출력 |
|---|---:|---|
| 모든 행이 판정 또는 미선별 | 0 | CSV·감사 JSON 생성 |
| 행 중 보류가 있음 | 2 | CSV·감사 JSON 생성; `decision_reason` 확인 |
| 참조 해시·입력 구조·경로 등 오류 | 2 | 라벨 출력 생성 전 중단 |

감사 JSON에는 입력·출력·실행 코드 해시, 환경, 결합 개수와 상태별 개수를 기록한다. 원음 추출·모델 학습·추론·참조 재적합·임계값 선택이 수행되지 않았음을 구분한다. 로컬 경로와 실제 입력/결과는 공개 Git에 올리지 않는다.

## 가상 입력으로 연결 확인

`examples/scoring_features.synthetic.csv`, `examples/scoring_predictions.synthetic.csv`는 실제 노래·실제 모델 결과가 아닌 소프트웨어 동작 확인용 가상 데이터다. 예측값과 품질 표기도 테스트용이다. 원본 참조표를 로컬에 공급한 뒤 다음 명령으로 확인할 수 있다.

```bash
python3 03_classification/difficulty_rules/classify_difficulty.py \
  --features 03_classification/difficulty_rules/examples/scoring_features.synthetic.csv \
  --predictions 03_classification/difficulty_rules/examples/scoring_predictions.synthetic.csv \
  --reference 03_classification/difficulty_rules/specification/local_only/reference_801.csv \
  --output 03_classification/difficulty_rules/local_only/synthetic_labels_run01.csv \
  --audit 03_classification/difficulty_rules/local_only/synthetic_audit_run01.json
```

가상 입력은 의도적으로 보류를 포함한다. 따라서 결과가 정상 저장되어도 종료 코드는 2다. 이는 음악 난이도 분류 성능 실험이 아니다.

## 계산 함수만 사용

`difficulty_scoring.load_reference(path)`로 원본 참조표를 검증한 뒤 `score_features(feature_row, reference)`를 호출하면 S 성분과 이진 라벨을 얻는다. 이 순수 계산 함수는 1차 선별이나 품질 검증을 대신하지 않는다. 실제 파이프라인에는 `classify_difficulty.py` 또는 `classify_track()`을 사용한다.

## 검증

```bash
python3 -m unittest discover -s 03_classification/difficulty_rules/tests -p 'test_scoring.py' -v
```

단위 테스트는 가상 데이터로 수식·분기·결합·파일 보존을 확인한다. 참조 파일은 공개 테스트에 포함하지 않는다. 실제 고정 참조와 기존 100곡 저장 결과를 사용한 계산 재현 방법과 결과는 [SCORING_VALIDATION.md](SCORING_VALIDATION.md)에 별도로 기록한다.
