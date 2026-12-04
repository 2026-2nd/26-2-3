# 지도학습 회귀 모델 — RandomForest vs XGBoost (`rf_xgb_fixed050_v1`)

담당: 회귀 모델링 팀원 (박진호).

FMA 5,258곡의 음향 특성 15개로 Echo Nest Danceability(연속값)를 예측하는 회귀 모델을 두 알고리즘(RandomForest, XGBoost)으로 학습·비교한다. 두 모델의 예측값이 **모두 0.50을 넘는 곡**을 "춤추기 좋은 곡" 후보로 선별한다. 라인댄스 수집 곡은 사용하지 않는다.

이 실행은 기존 동결 모델(XGBoost B15, `results/modeling/`)을 덮어쓰지 않는 **별도 실행**이다.

## 실행 방법

저장소 루트에서 실행한다. 이 폴더의 `requirements.txt`는 루트 `requirements.txt`와 같은 버전으로 고정했다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r 02_modeling/regression/requirements.txt

python 02_modeling/regression/train_rf_xgb_fixed050.py      # 학습·평가·선별 (약 6분, CPU 2코어 기준)
python 02_modeling/regression/plot_rf_xgb_fixed050.py       # 그래프 8개 생성
```

- 한글 글꼴은 설치된 Malgun Gothic / AppleGothic / NanumGothic / Noto Sans KR 순으로 찾는다. 없으면 `--font <.ttf 경로>`로 지정한다.
- 다른 위치의 입력을 쓸 때는 `--dataset`, `--splits`, `--metadata` 인자를 사용한다. 하이퍼파라미터 탐색 횟수는 `--n-iter` (기본 20)이다.

### 입력 (공통 데이터 경로, Git 미포함)

| 경로 (저장소 루트 기준) | 내용 | 이번 실행 SHA-256 (앞 12자) |
|---|---|---|
| `data/processed/modeling_dataset_15.csv` | `track_id` + 15개 특성 + `danceability` | `8fdebc2bfd2d` |
| `data/original/data/splits.csv` | 아티스트 분리 고정 분할 | `bc260fe4c207` (기존 `run_audit.json`과 동일) |
| `data/original/data/track_metadata.csv` | `artist_id`, `genre_top` (그룹·집계용, 모델 입력 아님) | `dae4226f7e67` |

전체 해시는 [results/run_audit.json](results/run_audit.json)에 기록했다. 이번 입력은 팀 EDA 패키지(`EDA_Analysis/input/`)의 사본이다.

### 출력

| 위치 | 내용 | Git |
|---|---|---|
| `02_modeling/regression/results/` | 성능·중요도·민감도 등 집계표, 실행 기록 | 포함 |
| `02_modeling/regression/figures/` | 그래프 8개 | 포함 |
| `results/modeling_rf_xgb_fixed050_v1/` | 곡별 예측, 선별 곡 목록 (`danceable_songs_top_both.csv`) | 제외 (.gitignore) |
| `models/rf_xgb_fixed050_v1/` | 최종 모델 `.joblib` | 제외 (.gitignore) |

## 실험 설계

| 항목 | 내용 |
|---|---|
| 정답 | Echo Nest `danceability` (회귀) |
| 입력 | `docs/CONTRACTS.md` 순서의 15개 특성 + 결측 표시 2개 (`tempo_missing`, `regularity_missing`) = 17개 |
| 결측 처리 | BPM 142곡, 규칙성 152곡. RF·Ridge는 Pipeline 안에서 학습 fold 중앙값으로 대체하고, XGBoost는 결측 기본 분기를 사용한다. 0으로 채우지 않는다. |
| 분할 | 기존 고정 분할 Train 3,678 / Validation 797 / Test 783 (약 70/15/15). 분할 간 아티스트 교집합 0 |
| 비교 모델 | 중앙값 예측(기준선), Ridge(선형 기준선), **RandomForest**, **XGBoost** |
| 튜닝 | Train 안에서 `GroupKFold(5, artist_id)` + `RandomizedSearchCV` 20회, CV RMSE 기준. seed 42 |
| 평가 | Validation으로 비교한 뒤 Train+Validation으로 재학습하고 Test를 1회 평가한다. 지표는 MAE, RMSE, R², Spearman |
| 선별 (주 기준) | 전체 곡을 아티스트 5-fold로 나눠 OOF 예측하고, **RF·XGB 예측 모두 > 0.50**인 곡을 선별한다 |
| 선별 (비교 기준) | > 0.59, > 0.60, 모델별 예측 중앙값(이전 v1 방식). [threshold_sensitivity.csv](results/threshold_sensitivity.csv)에 따로 기록하며 주 기준과 섞지 않는다 |

OOF 예측을 쓰는 이유는, 학습에 사용한 곡을 그대로 예측하면 값이 과적합되어 기준 통과 수가 부풀려지기 때문이다.

## 결과 (2026-12-02 실행, Python 3.12.3 / Linux)

### Test 783곡

| 모델 | MAE ↓ | RMSE ↓ | R² ↑ | Spearman ↑ |
|---|---:|---:|---:|---:|
| 중앙값 기준선 | 0.1604 | 0.1931 | −0.008 | — |
| Ridge 선형 기준선 | 0.0985 | 0.1248 | 0.579 | 0.803 |
| RandomForest | 0.0904 | 0.1131 | 0.654 | 0.806 |
| **XGBoost** | **0.0892** | **0.1123** | **0.659** | **0.808** |

- Validation에서도 XGBoost가 가장 좋았다 (MAE 0.0933, RMSE 0.1191, R² 0.628).
- 예측 > 0.50 판정을 실제 원점수 > 0.50 여부와 비교한 결과(Test): RandomForest 정확도 0.820 / F1 0.813, XGBoost 정확도 0.812 / F1 0.808.
- 실제 점수가 0.45~0.55인 곡 136곡의 MAE는 약 0.066이다. 기준 부근 곡은 판정이 뒤집힐 수 있다.

### '춤추기 좋은 곡' 선별 (전체 5,258곡, OOF 예측)

| 기준 | 두 모델 모두 통과 | 비율 | 실제 > 기준 대비 정밀도 / 재현율 |
|---|---:|---:|---|
| **> 0.50 (주 기준)** | **2,270곡** | 43.2% | 0.828 / 0.756 |
| > 0.59 (비교) | 1,366곡 | 26.0% | 0.805 / 0.654 |
| > 0.60 (비교) | 1,273곡 | 24.2% | 0.805 / 0.637 |
| > 모델별 예측 중앙값 (이전 방식, 비교) | 2,514곡 | 47.8% | 0.823 / 0.787 |

RF 단독으로는 2,357곡, XGB 단독으로는 2,410곡이 0.50을 넘었다. 실제 원점수가 0.50을 넘는 곡은 2,485곡이다.

### 해석과 한계

- 두 모델 모두 `onset_strength_mean`의 중요도가 가장 높고(RF 0.52, XGB 0.44), 그다음이 `rms_std`와 `beat_clarity`이다. EDA의 상관 순위와 같은 방향이다. 다만 불순도 기반 중요도는 상관된 특성 사이에서 나뉘므로 인과 효과로 해석하지 않는다.
- RandomForest는 Train RMSE 0.078과 Validation RMSE 0.122의 차이가 커서 과적합 경향이 있다. XGBoost는 0.109 대 0.119로 차이가 작다 (그림 06, 07).
- XGBoost 탐색에서는 learning_rate가 작고 max_depth가 얕을수록 CV RMSE가 낮았다 (그림 08).
- 선정 비율이 장르에 따라 크게 다르다 (Hip-Hop 84%, Electronic 73%, Rock 21%, Classical 5%). 같은 기준을 적용했을 때 생기는 구성 차이이며, 장르별 기준을 따로 두지 않았다.
- 0.50은 EDA에서 분포상의 자연 경계가 확인되지 않은 잠정 기준이다. 예측 점수는 Echo Nest 점수의 추정이며, 실제 사람의 춤 적합성이나 안무 난이도와는 다른 개념이다.
- 튜닝 무작위성과 라이브러리 버전에 따라 XGBoost 최적 파라미터가 달라질 수 있다. 다른 버전에서 실행한 사전 실험에서는 Test R²가 0.669였다. 이 표는 위 고정 버전의 결과이다.

## 그래프 (`figures/`)

| 파일 | 내용 |
|---|---|
| 01_model_performance_test.png | Test MAE·RMSE·R² 비교 (지표별로 패널을 나눔) |
| 02_actual_vs_pred_test.png | Test 실제 vs 예측 산점도 (로컬 곡별 예측 필요) |
| 03_feature_importance.png | RF·XGB 피처 중요도 |
| 04_prediction_distribution_threshold.png | OOF 예측 분포와 0.50 기준선 |
| 05_genre_selection_rate.png | 장르별 선정 비율 |
| 06_learning_curves.png | RF 트리 수 / XGB 라운드별 Train·Validation RMSE |
| 07_overfitting_split_rmse.png | 분할별 RMSE (과적합 확인) |
| 08_hyperparameter_search.png | 하이퍼파라미터 탐색 결과 |

## 집계표 (`results/`)

`validation_metrics.csv`, `test_metrics.csv`, `split_metrics_overfitting.csv`, `test_threshold050_classification.csv`, `test_near_threshold_error.csv`, `test_genre_errors.csv`, `feature_importance.csv`, `hyperparameter_search.csv`, `xgb_learning_curve.csv`, `rf_learning_curve.csv`, `oof_metrics_all.csv`, `oof_prediction_histogram.csv`, `oof_top_both_vs_true_top.csv`, `threshold_sensitivity.csv`, `genre_top_rates.csv`, `summary.json`, `run_audit.json`. 곡을 식별할 수 있는 열(track_id 등)은 포함하지 않는다.

## 검증 상태

- Linux, Python 3.12.3과 위 고정 버전으로 전체 학습·평가·그래프 생성을 실제 실행했다.
- Windows/VSCode에서는 실행을 검증하지 않았다.
- `.joblib` 모델과 곡별 CSV는 공개 범위 검토 전이므로 Git에 올리지 않는다.
