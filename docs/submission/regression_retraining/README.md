# FMA V2 회귀 재학습 검증 증빙

2026-12-04 11:12 KST 완료 · 제출 기준 커밋 `45e1bd6056ce55f122bb7cef1d3c85a60aaa77ca` · 종료 코드 0.

기존 제출 실험과 동일한 코드, 학습 입력 및 분할을 사용하여 **별도 로컬 작업 환경에서 실제 재학습을 수행**하였다. 모델과 평가 기준을 새로 선택하거나 원래 제출 산출물을 교체한 것이 아니다. 새 독립 Test가 아니라 기존 고정 분할의 재실행이다.

## 1. 검증 결과

| 항목 | 기존 결과 | 재학습 결과 |
| --- | ---: | ---: |
| RF Test MAE | 0.0904 | 0.0904 |
| RF Test RMSE | 0.1131 | 0.1131 |
| RF Test R² | 0.6542 | 0.6542 |
| XGBoost Test MAE | 0.0892 | 0.0892 |
| XGBoost Test RMSE | 0.1123 | 0.1123 |
| XGBoost Test R² | 0.6592 | 0.6592 |
| 두 모델 OOF > 0.50 교집합 | 2,270 | 2,270 |

- 원본 코드 Git blob과 입력 CSV 3개 SHA-256 일치. 고정 Train/Validation/Test 3,678/797/783곡, 아티스트 분할 교집합 0.
- Validation·Test·OOF 공개 지표표 40개 항목 모두 일치(수치 38개와 중앙값 기준선의 정의되지 않은 Spearman 공란 2개 포함).
- 재학습 공개 산출물 17개 중 16개 Git blob 완전 일치. 실행 시각·환경·소요시간을 기록한 `run_audit.json`만 차이가 발생하였다.
- 원래 최적 하이퍼파라미터, OOF 교차 집계 및 4개 선별 기준별 후보 수가 동일하였다.
- 실제 학습 소요시간 164.2초. 이 시간은 실행 당시 환경의 측정값이며 다른 PC의 예상 시간이 아니다.

## 2. 실행 계약과 재실행

| 항목 | 원래 실험 | 검증 실행 |
| --- | --- | --- |
| Python | 3.12.3 | 3.13.5 |
| 운영 환경 | Linux | Linux |
| xgboost 배포판 | xgboost-cpu | xgboost |
| 핵심 런타임 버전 | numpy 2.3.5 / pandas 2.2.3 / scipy 1.17.0 / scikit-learn 1.8.0 / xgboost 3.1.3 / joblib 1.5.3 | 동일 |
| Seed | 42 | 42 |
| 탐색 및 분할 | 모델별 20개 조합, Train 내 GroupKFold(5) | 동일 |
| 실행 스레드 | 원래 명령의 기본값 | 4 |

기존 [회귀 코드 및 실행 설명](../../../02_modeling/regression/README.md), [통합 실행 안내](../../SUBMISSION.md)를 따른다. 승인된 팀 내부 원본 `FMA_LineDance_Project.zip`에서 다음 3개 파일을 원래 위치에 복원하고 감사 JSON의 SHA-256과 비교한다. 파일은 본 증빙에 포함하지 않는다.

| 상대 경로 | 역할 |
| --- | --- |
| `data/processed/modeling_dataset_15.csv` | 15특성 및 Danceability 정답 |
| `data/original/data/splits.csv` | 고정 분할 |
| `data/original/data/track_metadata.csv` | artist_id 및 genre_top |

기존 제출 결과를 덮어쓰지 않도록 별도 worktree 또는 복사본에서 실행한다. [회귀 requirements](../../../02_modeling/regression/requirements.txt)를 사용하고 원래 환경과 다를 경우 버전을 기록한다.

~~~powershell
python 02_modeling/regression/train_rf_xgb_fixed050.py --n-iter 20 --jobs 4
~~~

검증 당시 환경 변수는 PYTHONHASHSEED=42, OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1이었다. 동일 명령을 다른 환경에서 실행하면 바이트 단위 결과 일치가 보장되는 것은 아니다. 기존 제출용 실행기의 `retrain-regression` 명령은 별도로 원래 EDA_Analysis.zip이 필요한 경로이며 이번 실제 실행은 위 원본 학습 코드를 직접 호출한 것이다.

## 3. 증빙 파일

| 파일 | 근거 |
| --- | --- |
| [retraining_audit.json](retraining_audit.json) | 원래/재실행 환경, 해시, 검증 판정 및 한계 |
| [aggregate_blob_comparison.csv](aggregate_blob_comparison.csv) | 공개 집계 17개 Git blob 비교 |
| [metric_comparison.csv](metric_comparison.csv) | Validation·Test·OOF 40개 항목 비교 |
| [threshold_comparison.csv](threshold_comparison.csv) | 선별 기준별 개수 비교 |
| [training_log.txt](training_log.txt) | 실제 학습 stdout 원문(공개 집계·설정만 포함) |
| [training_exit.txt](training_exit.txt) | 원래 실행 종료 코드 |

증빙의 원천은 팀 내부 검증 패키지 `Team3_regression_retraining_verification.zip` (SHA-256 `cedebfa730b24e57996a6c4a817ca1e8ccd550540acc2b72ae7cc7cc870a5dd8`)이다. 위 6개 파일은 패키지의 해당 증빙 원문과 Git blob 해시가 동일하도록 이관한다. `training.log`와 `training.exit`는 공개 가능한 집계 로그임을 구분하기 위해 이름만 변경한다. 감사 JSON의 no public upload는 실제 재학습 당시 원본 데이터·모델 및 증빙을 아직 GitHub에 추가하지 않았다는 실행 당시 기록이다.

## 4. 해석 및 제한

- 공개 집계의 재현은 원본 곡별 예측의 동일성을 의미하지 않는다. 곡별 Test 예측 CSV 해시 불일치가 있었고 원래 곡별 파일이 없어 수치 차이의 원인과 크기는 확인하지 못했다.
- 기존 동결 System A 모델은 교체하지 않는다. S 기준식, CNN/GRU/MLP, 30곡·61곡 추론, REMIX 및 원음 재추출은 이번 재학습 범위가 아니다.
- 승인된 학습 입력을 별도로 확보해야 한다. 공개 저장소만으로 전체 연구를 재학습할 수 있다고 주장하지 않는다.
- 이 변경은 기존 실행 결과를 보존하는 **별도 검증 기록의 문서화**에 한정한다. 학습 코드, 데이터, 기존 결과 파일, 모델, 임계값, CI 설정을 변경하지 않는다.
