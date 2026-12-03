<p align="center">
  <img src="docs/assets/banner.svg" alt="Danceability × Line Dance — 아주대학교 기계학습기초 3팀" width="100%">
</p>

<h3 align="center">음향 특성 기반 Danceability 예측 및 라인댄스 음악 분석·변형</h3>

<p align="center">
  아주대학교 2026학년도 2학기 <b>기계학습기초</b> · 3팀<br>
  팀장 <a href="https://github.com/km-minsang">김민상</a> · 팀원 <a href="https://github.com/kimseyoung123">김세영</a>, <a href="https://github.com/jeromepark0514-byte">박진호</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge" alt="XGBoost">
  <img src="https://img.shields.io/badge/librosa-audio-8A2BE2?style=for-the-badge" alt="librosa">
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
</p>

<p align="center">
  <a href="#1-연구-배경-및-목표">배경</a> ·
  <a href="#2-전체-연구-흐름">연구 흐름</a> ·
  <a href="#3-데이터-및-공통-평가-기준">데이터</a> ·
  <a href="#4-기존-실험의-핵심-결과">핵심 결과</a> ·
  <a href="#5-연구-과정과-한계">한계</a> ·
  <a href="#7-실행-환경-및-시작-방법">시작하기</a> ·
  <a href="#8-협업-및-제출">협업</a>
</p>

---

> [!NOTE]
> **2026-12-01 통합 초안** — EDA, 프로젝트 구조, FMA 회귀는 PR #1~#3을 통해 병합되었다. 외부 점수·음향 추천 실험의 원본 코드와 공개 집계표도 이관하고 기존 입력으로 재검증했다. 난이도 분류·변형 코드와 제한 입력은 후속 반영한다. 팀원 작업물이 들어오면 구성과 결과를 함께 갱신한다.

> [!TIP]
> **Research V2 진행 중** — 변경된 연구 방향(Danceability 1차 선별 → 초급 라인댄스 적합성 O/X 판별 → 검증·REMIX)은 [`research-v2`](https://github.com/2026-2nd/26-2-3/tree/research-v2) 브랜치에서 진행한다. 작업 안내는 [README_v2](https://github.com/2026-2nd/26-2-3/blob/research-v2/README_v2.md), 검증 현황은 [04_validation](https://github.com/2026-2nd/26-2-3/tree/research-v2/04_validation)을 참고한다.

## ✨ 한눈에 보기

<table>
  <tr>
    <td align="center" width="25%">
      <sub>FMA 회귀 · XGBoost · Test 783곡</sub><br>
      <h2>R² 0.660</h2>
      <sub>MAE 0.0893 · RMSE 0.1122</sub>
    </td>
    <td align="center" width="25%">
      <sub>초급 vs 고급 (30곡, 5-fold)</sub><br>
      <h2>76.7%</h2>
      <sub>Logistic Regression · AUC 0.853</sub>
    </td>
    <td align="center" width="25%">
      <sub>라인댄스 vs 발라드 (46곡, 5-fold)</sub><br>
      <h2>89.1%</h2>
      <sub>Logistic Regression · AUC 0.942</sub>
    </td>
    <td align="center" width="25%">
      <sub>발라드 16곡 · 규칙적 비트·강</sub><br>
      <h2>+0.121</h2>
      <sub>동결 모델 예측 평균 변화</sub>
    </td>
  </tr>
</table>

<sub>모두 탐색적 결과이며, 독립 외부 테스트 성능 또는 실제 춤 적합성 개선으로 해석하지 않는다. 자세한 조건은 [핵심 결과](#4-기존-실험의-핵심-결과)를 참고한다.</sub>

## 1. 연구 배경 및 목표

음악의 음향 특성과 춤추기 쉬움(Danceability)의 관계를 지도학습으로 분석한다. FMA 기반 회귀 모델을 구축한 뒤 라인댄스 음악에 적용하고, 수집된 난이도 집단의 음향 차이 및 리듬 보강에 따른 예측값 변화를 분석한다.

| | 실험 | 내용 |
| :---: | --- | --- |
| 🎯 | **본실험** | FMA 음향 특성 → Echo Nest Danceability 회귀 예측 |
| 💃 | **응용 실험** | 초급·고급 안무에 사용된 음악 집단 비교 및 특성 중요도 분석 |
| 🥁 | **변형 실험** | 규칙적인 타격음 보강과 불규칙 리듬 대조군의 변형 전후 비교 |

> [!IMPORTANT]
> Danceability 예측 점수, 안무 난이도, 실제 사람의 춤 적합성은 서로 다른 개념이다. 음악만으로 안무 난이도를 유일하게 결정하거나, 모델 점수 상승을 실제 춤 적합성 개선이라고 단정하지 않는다.

## 2. 전체 연구 흐름

```mermaid
flowchart TD
    A[FMA 데이터 수집 · 전처리 · EDA] --> B[13개 / 15개 음향 특성]
    B --> C[회귀 모델 비교 · 튜닝 · 중요도]
    C --> D[동결 Danceability 예측 모델]
    D --> E[외부 라인댄스 분포 · 추천 탐색]
    E --> F[기존 가설의 한계 검토]
    F --> G[난이도 집단 분류 · 중요 특성 분석]
    G --> H[규칙적 비트 강화 · 불규칙 대조군]
    D --> I[변형 전후 예측값 평가]
    H --> I
    I --> J[재현성 · 한계 · 최종 보고서]
```

## 3. 데이터 및 공통 평가 기준

| 실험 | 데이터 | 평가 |
| --- | --- | --- |
| FMA 회귀 | 5,258곡, 15개 특성(기존 13개 포함) | 아티스트 단위 고정 Train 3,678 / Validation 797 / Test 783 |
| 외부 분포 | Spotify 점수가 확보된 라인댄스 32곡 | 같은 출처 비교, 장르·인기도 매칭 |
| 기존 추천 | FMA 신규 후보 498곡, 실제 음향 참조 1곡 | 거리 기반 20곡 후보, 구간 민감도 |
| 난이도 집단 | 초급 15곡 / 고급 15곡 | 5-fold 교차검증 |
| 선곡 집단 비교 | 라인댄스 30곡 / 발라드 16곡 | 5-fold 교차검증 |
| 리듬 변형 | 발라드 16곡 × 세 변형 조건 | 동결 FMA 모델의 대응 표본 전후 비교 |

응용 실험은 총 93곡의 음향 특성에서 시작한다. 초급·고급은 수집 파일명·폴더 표기를 사용한 임시 집단 라벨이며, 개별 안무 등급의 전수 검증은 아직 완료되지 않았다. FMA 회귀와 탐색적 교차검증 성능을 구분한다.

📚 자세한 데이터 출처와 실험 조건: [DATA_SOURCES](docs/DATA_SOURCES.md) · [CONTRACTS](docs/CONTRACTS.md) · [특성 정의](docs/features.md)

## 4. 기존 실험의 핵심 결과

다음 표는 팀 내부 원본 FMA 프로젝트 및 2026-11-30 Sprint의 저장된 결과를 요약한 것이다. FMA 회귀 코드 및 비식별 집계표는 이관했다. 외부 분포·추천의 코드 및 집계표도 이관했다. 원본 모델·곡별 데이터 및 난이도 분류·변형 코드는 별도 보관 또는 후속 반영 상태이다.

### 📈 FMA 회귀 — XGBoost, 15개 특성, 독립 Test 783곡

| MAE ↓ | RMSE ↓ | R² ↑ |
| ---: | ---: | ---: |
| 0.0893 | 0.1122 | 0.6597 |

비교 모델: Dummy, BPM-only, Linear Regression, Random Forest, XGBoost, MLP. 모델 선정은 Validation MAE 기준이며, 기존 확정 분할과 타깃을 보존한다.

### 🔎 외부 점수 분포 및 기존 추천 탐색

라인댄스 32곡의 Spotify 중앙값은 0.6845, IQR은 0.61625–0.79675였다. 장르·인기도를 매칭한 160곡과 비교한 분산 검정의 보정 p값은 0.0846으로, 보편적 집중 범위의 근거는 부족하다. 별도의 실제 음향 참조 1곡으로 신규 후보 498곡 중 20곡을 선정했으나, 참조 구간을 바꾸면 공통 후보가 2곡에 그쳤다. 이러한 한계를 유지한다. [실험·재검증 안내](docs/LINEDANCE_REFERENCE.md) · [결과 확인 노트북](notebooks/03_linedance_reference/summary.ipynb).

### 💃 라인댄스 응용 — 탐색적 5-fold 교차검증

| 비교 | 모델 | 정확도 | ROC-AUC |
| --- | --- | ---: | ---: |
| 초급 vs 고급 (30곡) | Logistic Regression | 76.7% | 0.853 |
| 초급 vs 고급 (30곡) | Random Forest | 76.7% | 0.800 |
| 라인댄스 vs 발라드 (46곡) | Logistic Regression | 89.1% | 0.942 |

난이도 집단 비교에서 박자 선명도(Beat Clarity)가 중요한 특성으로 나타났다. 표본 수가 작고 장르·수집 방식의 교란 가능성이 있으므로 독립 외부 테스트 성능 또는 인과 효과로 해석하지 않는다.

### 🥁 음악 변형 — 발라드 16곡의 동결 모델 예측값

| 조건 | 예측 평균 | 평균 변화 |
| --- | ---: | ---: |
| 원곡 | 0.458 | — |
| 규칙적 비트·강 | 0.579 | +0.121 |
| 불규칙 비트·강 | 0.433 | −0.026 |

규칙적 비트·강 조건에서 16곡 모두 예측값이 상승했다. 실제 사람이 춤추기 쉬워졌는지는 별도의 청취·사용 평가가 필요하다.

## 5. 연구 과정과 한계

초기 1,500곡 예비실험, 외부 점수 분포 분석, 고급 15곡 집중 가설 검증, D4 및 93곡 비교 분석을 거쳐 연구를 확장했다. 기존 점수 척도 차이와 추천 구간 민감도, 집중 가설의 통계적 근거 부족을 확인한 과정도 기록한다.

- 🗂️ [연구 이력](docs/RESEARCH_HISTORY.md)
- 🧪 [실험 목록 및 채택 상태](docs/EXPERIMENT_LOG.md)
- 📍 [현재 진행 상태](docs/PROJECT_STATUS.md)

## 6. 저장소 구성

아래는 통합 목표 구조이다. 현재 들어 있는 코드와 향후 반영될 항목은 [ARCHITECTURE](ARCHITECTURE.md)에서 구분한다.

<details>
<summary><b>📁 디렉터리 구조 펼치기</b></summary>

```text
26-2-3/
├── README.md · AGENTS.md · ARCHITECTURE.md
├── .github/pull_request_template.md
├── requirements.txt
├── configs/                  # 고정 실험 조건 기록
├── docs/                     # 데이터·협업·재현·연구 이력
├── data/                     # 기존 FMA 경로 유지
├── src/                      # FMA 수집·특성 추출·향후 모델링
├── models/                   # 모델 보관 안내
├── notebooks/                # 단계별 실행·결과 확인
├── results/ · figures/       # 결과표·시각화
├── experiments/linedance/    # 응용 실험의 독립 실행 루트
├── tests/                    # 검증 안내 및 향후 테스트
└── reports/                  # 제안서·최종 보고서·발표
```

</details>

## 7. 실행 환경 및 시작 방법

Windows + VSCode, 일반 Python 가상환경을 기본 안내 환경으로 사용한다. 기존 FMA 실험의 기록된 Python은 3.12.14이며, 기존 요구사항과 실제 실행 기록을 우선한다. Windows에서 전체 원본 실험이 재현되었다고 주장하지 않는다.

```powershell
git clone https://github.com/2026-2nd/26-2-3.git
cd 26-2-3
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> [!WARNING]
> 루트 requirements는 기존 FMA 모델링 환경으로 확장했다. 원본 데이터 및 모델링 입력이 필요하므로 이 저장소만으로 전체 실험을 재현할 수 있는 상태는 아니다. [설치 및 실행 안내](docs/SETUP_GUIDE.md), [EDA](docs/EDA.md), [공개 범위](docs/UPLOAD_SCOPE.md)를 먼저 확인한다.

### ⚡ FMA 회귀 결과 바로 확인

- [모델링 및 재현 안내](docs/FMA_MODELING.md)
- [기존 결과표](results/modeling/)
- [결과 확인 노트북](notebooks/02_fma_modeling/summary.ipynb)
- `python src/plot_saved_modeling_summary.py` (기존 집계표에서 그래프 8개 생성, 원본 음원 불필요)

## 8. 협업 및 제출

| 문서 | |
| --- | --- |
| 🤝 [협업 규칙](docs/COLLABORATION.md) · [AI 공통 지침](AGENTS.md) | 브랜치·PR·리뷰 규칙 |
| 🔬 [실험 절차](docs/ML_WORKFLOW.md) · [실험 계약](docs/CONTRACTS.md) | 데이터·분할·지표 공통 기준 |
| 🧭 [결정 사항](docs/DECISIONS.md) · [자료 인벤토리](docs/ARTIFACT_INVENTORY.csv) | 채택·보류 결정과 자료 목록 |

목적별 브랜치에서 코드와 문서를 관리한다. 팀원이 직접 PR을 생성·검토·병합하며 main에는 직접 push하지 않는다. 미채택 실험은 별도 브랜치에 보존하고 연구 이력에서 참조한다. 공개 저장소에는 재배포 제한 음원, 개인정보, 인증 정보 및 공개 조건 미확인 자료를 올리지 않는다.

---

<p align="center"><sub>Ajou University · Machine Learning Basics · Team 3 · 2026 Fall</sub></p>
