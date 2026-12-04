# 30초 음원용 3특성 S 기준 — 별도 버전

2026-12-03 · `clip30_three_features_v1` · `beginner_binary_clip30_v1`

세 특성의 수학적 정의와 동일 가중치 S 공식을 유지하면서, 분석 구간·관측량 조건·참조 분포를 30초 입력에 맞춘다. 이 모듈은 **규칙 라벨 생성 코드**이며 RF·XGBoost·CNN을 학습하거나 실행하지 않는다. 기존 전곡 버전은 상위 폴더에 그대로 보존한다.

## 바로 사용할 기준

| 항목 | 30초 버전 |
| --- | --- |
| 1차 선별 | `pred_RandomForest > 0.50 AND pred_XGBoost > 0.50` |
| S 입력 | `tempo_bpm`, `pulse_clarity`, `onbeat_support_deficit` |
| 관측량 | 25~30초, 검출 박 지점 17개 이상(간격 16개 이상) |
| 박 간격 품질 | 기존 정의의 규칙적 간격 비율 ≥ 0.85, 큰 간격 이탈 비율 ≤ 0.04 |
| 참조 분포 | 고정 Train 중 품질 통과한 30초 음원 **782곡** |
| S | `(P_tempo + 100 - P_pulse + P_deficit) / 3` |
| 초급 O | **반올림 전 S ≤ 39.89769820971866** |
| 초급 X | **반올림 전 S > 39.89769820971866** |
| 보류·미선별 | 라벨 빈칸, X로 변환하지 않음 |

17개 박은 짧은 구간의 최소 관측량을 정한 **잠정 기술적 선택**이다. PDF·논문에서 제시한 난이도 경계가 아니며, 두 번의 8카운트 첫박을 검출했다는 뜻도 아니다. S의 1/3 분위수 역시 사람의 실제 초급 경계를 검증한 수치가 아니다.

## 무엇이 유지되고 달라졌는가

| 항목 | 기존 전곡 버전 | 새 30초 버전 |
| --- | --- | --- |
| 세 특성 수식 | 기존 정의 | 동일 PCM을 넣으면 동일 수치 |
| 분석 구간 | 입력 파일 전체 | 명시적인 25~30초 구간 |
| 최소 박 지점 | 97개 | 17개 |
| S 가중치·연산 순서 | 각 1/3 | 유지 |
| ECDF 참조 | 기존 801곡 | Train의 30초 특성 782곡 |
| 초급 경계 | 40.31072270772645 | 39.89769820971866 |
| 경계 산정 정책 | 참조 S의 1/3 선형 분위수 | 같은 정책, 새 Train 참조로 재산정 |
| 라벨 버전 | `beginner_binary_v1` | `beginner_binary_clip30_v1` |

BPM과 정규화된 두 지표에 음원 길이 비율을 곱하지 않는다. 길이가 달라지면 관측한 음악 내용과 지표 분포가 달라지므로 **30초 분포에서 백분위와 경계를 별도로 고정**한다. 새 입력 묶음이나 선별곡마다 참조·경계를 다시 만들지 않는다. [정확한 프로토콜·근거](docs/PROTOCOL.md)를 따른다.

## 실행 준비

Python 3.12, FFmpeg가 필요하다. 기존 모델 환경과 분리한다.

```bash
python3 -m venv .venv-clip30
source .venv-clip30/bin/activate
python3 -m pip install -r 03_classification/difficulty_rules/clip30/requirements.txt
```

Mac에 FFmpeg가 없으면 `brew install ffmpeg`로 설치한다. Linux에서 실행을 확인했으며 실제 Mac 기기 실행은 아직 검증하지 않았다.

팀 공유 ZIP의 **`reference_30s.csv`**를 다음 경로에 복사한다. 참조표는 공개 Git에 포함하지 않는다.

```text
03_classification/difficulty_rules/clip30/local_only/reference_30s.csv
```

참조 CSV를 Excel로 열어 다시 저장하거나 반올림하면 바이트 해시가 달라져 실행이 거부된다. 구버전 `reference_801.csv`로 대체하지 않는다.

## 1. 30초 음원에서 특성 추출

`audio_manifest.csv`의 열은 정확히 `track_id,audio_path` 두 개다. 상대 경로는 manifest 파일 위치를 기준으로 해석한다. [빈 헤더 예시](examples/audio_manifest.example.csv)를 복사해 실제 로컬 음원 경로를 넣는다.

```bash
python3 03_classification/difficulty_rules/clip30/extract.py \
  --manifest 03_classification/difficulty_rules/clip30/local_only/audio_manifest.csv \
  --audio-scope clip \
  --workers 2 \
  --output 03_classification/difficulty_rules/clip30/local_only/features_run01.csv \
  --audit 03_classification/difficulty_rules/clip30/local_only/extraction_run01.json
```

- FMA Medium은 이미 잘라진 클립이다. `clip`은 처음부터 최대 30초를 사용하고, 31초 초과 원본은 거절한다. 30.002초와 같은 코덱 여유 길이는 처음 30초를 사용한다.
- 실제 전곡 MP3에는 **`--audio-scope full`**을 명시한다. 시작점 `max(0, floor(전체 초/2)-15)`의 중앙 30초를 사용한다.
- 25초 미만은 보류하고, 25~30초 입력은 제로 패딩·반복·타임 스트레칭 없이 분석한다.
- 고정 샘플레이트 22,050Hz·모노, 기존 세 특성의 FFT/onset/박 추적·정규화를 유지한다. `detected_bpm`은 박 추적 진단값이며 S의 `tempo_bpm`을 대체하지 않는다.

## 2. 기존 회귀 예측 CSV에 S·O/X 추가

반드시 **현재 고정 0.50 버전의 원시 `all_predictions_oof.csv`**를 사용한다. 기존 중앙값 버전의 `top_both`와는 의미가 다르다.

```bash
python3 03_classification/difficulty_rules/clip30/classify.py \
  --features 03_classification/difficulty_rules/clip30/local_only/features_run01.csv \
  --predictions results/modeling_rf_xgb_fixed050_v1/all_predictions_oof.csv \
  --reference 03_classification/difficulty_rules/clip30/local_only/reference_30s.csv \
  --output 03_classification/difficulty_rules/clip30/local_only/labels_run01.csv \
  --audit 03_classification/difficulty_rules/clip30/local_only/labels_run01_audit.json
```

예측 CSV의 모든 행·순서·기존 셀 문자열을 보존하고 UTF-8 BOM으로 저장한다. `top_both`가 있으면 두 예측값의 strict `>0.50` 조건과 일치하는지 확인한다. 기존 출력에 덮어쓰지 않는다.

감사 JSON의 `counts.selected_by_numeric_threshold`, `labeled_among_selected`, `hold_among_selected`, `selected_hold_reasons`와 전체 O/X 수를 함께 보고한다. 보류가 있으면 **파일을 저장하고 종료 코드 2**를 반환한다. 입력 계약 오류도 코드 2이지만 출력은 생성하지 않으므로 콘솔·파일 존재·감사 내용을 함께 확인한다.

현재 통합모델의 `integration/predictions.csv`에는 이미 `s_*`, `difficulty_score`, `decision_status` 열이 있어 그대로 입력하면 열 충돌로 거부한다. 원시 회귀 CSV를 사용하거나, 필요한 1차 예측 열만 **별도 파일로 명시적으로 내보낸 뒤** 사용한다. 기존 결과를 자동으로 지우지 않는다.

## 3. CNN 등을 위한 독립 규칙 라벨

회귀 예측값 없이 S 기준 자체의 초급 여부를 만들 때만 `--features-only`를 사용한다.

```bash
python3 03_classification/difficulty_rules/clip30/classify.py \
  --features 03_classification/difficulty_rules/clip30/local_only/features_run01.csv \
  --features-only \
  --reference 03_classification/difficulty_rules/clip30/local_only/reference_30s.csv \
  --output 03_classification/difficulty_rules/clip30/local_only/independent_labels_run01.csv \
  --audit 03_classification/difficulty_rules/clip30/local_only/independent_labels_run01_audit.json
```

이때 `selection_policy=none`으로 기록한다. Danceability 선별까지 통과했다는 뜻이 아니다. 민상님의 모델 예측을 CNN의 정답으로 쓰지 않는다.

## 실제 적용·검증

901곡 중 **899곡 판정 가능: O 308 / X 591 / 템포 결측 보류 2**. 같은 30초 클립에 기존 97박 품질 조건을 적용하면 1곡만 통과했다. 이 수치는 처리 가능 비율이며 분류 정확도가 아니다. [검증 보고서](docs/VALIDATION.md)와 [집계 JSON](docs/validation_summary.json)을 참조한다.

- 참조와 경계: Train 784곡 중 품질 통과 782곡만 사용. Validation 117곡은 제외, Test 0곡.
- 901곡은 과거 전곡 품질 조건을 통과한 가용 집합이며 전체 FMA의 무작위 대표 표본이 아니다.
- 최신 회귀 OOF 선별 **2,270곡의 실제 곡별 파일이 없어 전수 적용은 미실행**이다.
- 기존 전곡 라벨과 새 라벨은 공통 899곡 중 754곡 일치, 145곡 차이. 정확도·타당성 지표가 아닌 버전 변경 영향이다.
- 기존 CNN은 전곡 S 라벨로 학습됐다. 이 작업에서는 재학습하지 않았으며 새 30초 기준의 모델로 이름을 바꾸지 않는다. 두 모델의 다음 비교에는 같은 라벨 버전을 사용한다.
- `feat/v2-integration`의 System A는 구버전을 직접 불러온다. 이 모듈을 추가하는 것만으로 자동 전환되지 않는다. 팀원이 새 규칙을 채택한 뒤 입력 구간·참조·계약을 명시적으로 연결해야 한다.

## 재현·테스트

```bash
python3 -m unittest discover -s 03_classification/difficulty_rules/clip30/tests -v
python3 -m unittest discover -s 03_classification/difficulty_rules/tests -p test_scoring.py -v
```

`calibrate.py`는 최초 참조 생성 과정을 재현하는 연구 도구다. 일반 적용 때 다시 실행하지 않는다. 현재 배포 참조·설정·교정 JSON 해시는 `frozen_checks.py`와 `calibration_30s.json`으로 고정한다. 재교정이 필요하면 새 버전·근거·검토 기록을 남긴다.
