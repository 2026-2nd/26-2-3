# 01. FMA 음향 특성과 Danceability — V2 EDA

2026년 12월 1일에 수행한 `EDA_Analysis.zip` 분석의 공개용 이관본이다. 기존 연구 이력은 유지하며, V2 회귀·초급 적합성 연구의 입력과 기준값 탐색을 지원한다. FMA 5,258곡, 기존 15개 음향 특성, Echo Nest Danceability, seed 42, 아티스트 고정 Train 3,678 / Validation 797 / Test 783을 유지한다. **통계·분포·변수 관계·기준값 탐색은 Train 3,678곡에 한정**했다. 검증용 라인댄스 30곡은 사용하지 않았다.

## 주요 결과

- 기존 점수 > 0.50: 1,648곡(44.8%); > 0.59: 1,112곡(30.2%); > 0.60: 1,060곡(28.8%). 0.50은 후보 폭을 유지하기 위한 잠정적 운영 기준이지 자연적으로 발견된 객관적 경계가 아니다.
- 온셋 강도 Pearson r=0.650, Spearman ρ=0.717. BPM Pearson r=-0.076. 온셋 강도 변화점 0.59(아티스트 재표집 0.57~0.62), 3성분 GMM 교차점 0.596; 모든 특성에 공통인 경계는 발견되지 않았다.
- 원본 EDA는 15개 분석, 코드 셀 17개, 그래프 17개(PNG·SVG), 결과 CSV 41개이다. 이 공개본은 노트북 17개 코드 셀·34개 설명 셀을 원본 그대로 보존하되 저장된 출력은 비웠다. 공개 집계 CSV 38개, 집계 그림 PNG 11개를 포함한다. 검증 JSON은 원본 내부 패키지의 재실행 기록이며 이 공개본을 새로 전체 재실행했다는 뜻이 아니다.

## 파일

| 파일 | 내용 |
| --- | --- |
| [EDA.ipynb](EDA.ipynb) | 전체 원래 EDA 코드 및 해석 (공개본 출력 제거) |
| [EDA_report.md](EDA_report.md) | 분석별 결과와 한계 |
| [danceability_threshold_analysis.md](danceability_threshold_analysis.md) | 0.50과 대안의 근거 |
| [modeling_recommendations.md](modeling_recommendations.md) | 회귀 모델링 참고 |
| [beginner_analysis.md](beginner_analysis.md) | 문헌 기반 적합성 및 CNN 참고 |
| [results/](results/) | 공개 가능한 집계표·원래 검증 기록 |
| [figures/PNG/](figures/PNG/) | 11개 집계 PNG |
| [reference/source_files.csv](reference/source_files.csv) | 원본 입력 및 명세의 SHA-256 |

## 로컬 실행 (Windows / VSCode)

공개 저장소에는 입력 CSV, 폰트, 곡별 분석값을 넣지 않는다. 이미 팀 내부에 공유된 **원본 EDA_Analysis.zip**을 저장소 외부 또는 Git에서 제외된 `local_inputs/`에 보관한다. 저장소 루트에서 다음을 실행한다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r 01_eda/requirements.txt
.\.venv\Scripts\python.exe 01_eda/prepare_inputs.py local_inputs/EDA_Analysis.zip --shared
```

`--shared`는 회귀 코드가 참조하는 공통 입력 3개를 기존 `data/processed/`, `data/original/data/` 위치에도 준비한다. 모든 원본 해시를 검증하고 다른 내용의 기존 파일을 덮어쓰지 않는다. 원본 ZIP이 다른 위치라면 해당 경로를 입력한다. 입력을 복원한 뒤 VSCode에서 `01_eda/`를 작업 폴더로 열고 `EDA.ipynb`의 커널을 위 `.venv`로 선택해 모두 실행한다. 노트북의 작업 디렉터리가 `01_eda/`인지 확인한다. 원본 노트북은 이 경로의 `input/`, `reference/`를 참조한다. 원래 실행 환경은 Linux/Python 3.12.14이며 Windows/Python 3.10용 의존성도 제공하지만 Windows 실행은 미검증이다.

## 공개 범위 및 재현 한계

곡별 `pca_scores.csv`, `train_plot_values.csv`, 정확한 개별 점수 배열 `target_ecdf.csv`와 곡별 관측값이 포함된 그림 02·03·08·13·14·15, 모든 SVG, 원본 음원/ZIP, 폰트 파일은 Git에 올리지 않는다. `.gitignore`로 로컬 재실행 산출물의 주요 제한 경로를 제외했다. 원래 결과와 그림은 팀 내부 ZIP에 보존한다. 17개 그림의 원래 대응표는 `results/figure_sources.csv`에 있으며 일부는 로컬에서만 재생성된다. 입력이 없는 공개 저장소만으로는 전체 재실행할 수 없다.

원본 분석의 0.50은 Echo Nest 정답값에 대한 후보 선정 기준이다. 이후 RF·XGBoost 예측값과는 별개의 결과로 구분한다. Linedancer 가이드는 안무 난이도에 관한 문헌이며 실제 초급 적합성 정답을 제공하지 않는다. 기존 30곡의 일부가 과거 연구에서 확인된 이력이 있으므로 완전히 미열람된 블라인드 표본이라고 주장하지 않는다.
