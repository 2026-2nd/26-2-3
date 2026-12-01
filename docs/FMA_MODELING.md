# FMA 회귀 모델링

## 반영 범위

2026-12-01: 팀 내부 FMA_LineDance_Project.zip의 기존 소스 5개 및 기존 환경 파일, 비식별 집계 결과 14개를 원래 경로로 이관한다. 원본 Git blob SHA-1 일치 검증을 수행했다. 공개 제한 입력과 모델 바이너리, 곡별 예측·SHAP 값 및 외부 데이터는 포함하지 않는다. 기존 결과의 이관이며 새 학습 결과가 아니다.

## 결과 확인 (원본 데이터 불필요)

```powershell
python -m pip install pandas matplotlib
python src/plot_saved_modeling_summary.py
```

공개 집계표에서 8개 그림을 figures/saved_modeling_summary/에 생성한다. 노트북은 notebooks/02_fma_modeling/summary.ipynb를 사용한다(Jupyter 환경 필요). 그림 생성 스크립트는 별도 복사본에서 실제 실행했다. 2026-12-01 후속 검증에서 원격 노트북의 코드 셀 2개를 새 임시 디렉터리의 Jupyter 커널에서 정상 실행하고 그림 8개 표시를 확인했다.

## 원본과 동일한 입력으로 재실행

기존 팀 내부 원본 패키지에서 다음 파일을 같은 상대경로로 공급해야 한다. SHA-256으로 입력을 검증하며, 이 문서는 파일 재배포를 허용하는 문서가 아니다.

| 파일 | SHA-256 |
| --- | --- |
| data/original/data/modeling_dataset.csv | 316fccf474d2b527555f8854b01562d001d6c6f29402260aaa70b929ccc95e4f |
| data/original/data/splits.csv | bc260fe4c207e47bb89848a3dc2905c7d16dd977e33b809f363caaa4d21744c3 |
| data/original/data/track_metadata.csv | dae4226f7e6799122a6a65c694e01991978ea8e7c865067f84e7daf3389a7d8e |
| data/processed/modeling_dataset_15.csv | 8fdebc2bfd2d596789cf43b89b671e17d498fcabb7a3a51d80d69a567c5cd6d3 |
| models/final_selected_model.joblib (동결 원본 추론용) | 72022c28d9191784e1433ae9dcaccd5f22a4d8efdf73f5afca6f6931802052c3 |

기록된 기존 Python 3.12.14와 requirements.txt 사용. Windows에서는 IANA 시간대 데이터가 없을 경우 tzdata 설치가 추가로 필요할 수 있다. 원본 코드 변경은 하지 않았다. 입력이 공급된 별도 복사본에서, 저장된 기존 결과를 덮어쓰지 않도록 새로운 실행 이름을 사용한다.

```powershell
python -m pip install -r requirements.txt
python src/reproduce_original.py --out results/reproduction_rerun --jobs 2
python src/modeling.py fit --run-name rerun_01 --jobs 2
python src/explain_models.py --kind original13 --run-name rerun_01
python src/modeling.py augment --run-name rerun_01
python src/explain_models.py --kind augmented15 --run-name rerun_01
python src/verify_model_artifacts.py --run-name rerun_01
python src/modeling.py freeze --run-name rerun_01
python src/modeling.py test --run-name rerun_01
python src/explain_models.py --kind augmented15 --run-name rerun_01 --plots-only
```

위는 기존 원본 README의 실행 순서이다. 이번에는 원본 전체 재학습을 수행하지 않았다. Test 결과를 이용해 모델을 다시 선택하지 않는다.

## 실험 및 해석

- 20개 초기 설정, 6개 비교 모델/기준선; 4개 학습 모델의 고정 설정으로 A13/B15 비교.
- Validation MAE 기준 선정 모델 XGBoost B15(0.0921573652), Test 783곡 MAE 0.0892830711 / RMSE 0.1122116100 / R² 0.6597262308.
- 기존 저장 표에 26개 동결 평가 조건과 Train-only 전처리 검증 기록이 있다. Dummy의 n_features는 일부 결과표에서 전달 열 수(13), validation에서는 실질 사용 피처 수(0)로 다르게 기록되며 실제 모델은 중앙값 기준선이다.
- 주요 SHAP 및 permutation 영향: onset_strength_mean, onset_density, beat_clarity 등. 특성 제거 실험과 구분하며 인과적 춤 적합도 효과로 해석하지 않는다.

## 이번 이관 검증

- 원본 Python 5개 구문 검사 통과.
- 13/15특성 기존 값 및 타깃 일치, 5,258곡과 Train 3,678 / Validation 797 / Test 783 확인; 아티스트 1,622명 및 분할 교집합 없음.
- 기존 Test 예측 783곡의 지표 재계산: MAE 0.08928307103563217, RMSE 0.11221161004485954, R² 0.6597262304133406. 기존 저장 지표와 수치 오차 범위 내 일치.
- 새 공개 집계 그래프 생성 스크립트 실행으로 그림 8개 확인. 기존 그래프 바이너리는 미이관.
- 원본 학습 및 SHAP 계산을 다시 실행한 것은 아니며, 기존 원본 모델과 곡별 입력은 별도 보관 상태이다.

## 2026-12-01 후속 이관 검증

- 원본 ZIP SHA-256: `e6964db0089709a3267928bca8c663349f99e8be55d0ae80471659bdd2696dc3`. ZIP CRC 검사 통과.
- 비교 기준 커밋: `439e7c8e2b13dec6b3453ea1867e724188618f32`.
- 기존 EDA 코드 3개와 신규 이관 코드 5개, 환경 파일 2개, 집계 결과 14개 등 원본 파일 24개에서 Git blob SHA-1을 직접 계산해 원격 Git 객체와 대조: **24/24 일치**. 추가 그림 생성 스크립트도 로컬 검증본과 동일하다.
- 원본에 저장된 Test 783곡 예측에서 MAE 0.08928307103563217, RMSE 0.11221161004485954, R² 0.6597262304133406을 재계산하였다. 저장 결과와 부동소수점 오차 범위에서 일치한다.
- 별도 임시 폴더에 공개 집계표와 그래프 생성 코드만 복사해 그림 8개 생성을 확인했다. 원격 노트북의 두 코드 셀을 Jupyter 커널에서 동일하게 실행하여 8개 그림 표시도 확인했다.
- 이번 결과 확인 환경: Python 3.13.5, numpy 2.3.5, pandas 2.2.3, matplotlib 3.10.8, scikit-learn 1.8.0, nbclient 0.10.4, nbformat 5.10.4, ipykernel 7.2.0. 기존 학습 환경(Python 3.12.14)과 구분한다.
- 원본 데이터부터 전체 재학습, 새로운 SHAP 계산, 공개 저장소에서의 전체 학습 재현은 수행하지 않았다. 기존 공개 범위와 팀원 PR 검토 방침을 유지한다.
