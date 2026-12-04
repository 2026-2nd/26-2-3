<p align="center">
  <img src="docs/assets/banner.svg" alt="Danceability × Line Dance — 아주대학교 기계학습기초 3팀" width="100%">
</p>

<h3 align="center">음향 특성 기반 Danceability 예측과 초급 라인댄스 음악 적합성 판별</h3>

<p align="center">
  아주대학교 2026학년도 2학기 <b>기계학습기초</b> · 3팀<br>
  팀장 <a href="https://github.com/km-minsang">김민상</a> · 팀원 <a href="https://github.com/kimseyoung123">김세영</a>, <a href="https://github.com/jeromepark0514-byte">박진호</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/XGBoost-189FDD?style=for-the-badge" alt="XGBoost">
  <img src="https://img.shields.io/badge/PyTorch-CNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CNN">
  <img src="https://img.shields.io/badge/FFmpeg-audio-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" alt="FFmpeg">
</p>

<p align="center">
  <a href="#1-문제-정의와-동기">문제 정의</a> ·
  <a href="#2-관련-연구와-선행-사례">관련 연구</a> ·
  <a href="#3-데이터">데이터</a> ·
  <a href="#4-방법">방법</a> ·
  <a href="#5-결과">결과</a> ·
  <a href="#6-한계-윤리-공정성">한계·윤리</a> ·
  <a href="#8-실행-환경과-시작-방법">시작하기</a>
</p>

---

> 음악의 소리만 듣고 **"이 곡으로 초급 라인댄스를 출 수 있을까?"** 를 판단하는 2단계 시스템을 만듭니다.
> 1단계에서는 FMA 5,258곡으로 학습한 회귀 모델이 Danceability를 예측해 후보곡을 고릅니다.
> 2단계에서는 라인댄스 등급 가이드에 근거한 템포·박 기반 점수 S로 초급 O/X를 판별합니다.
> 끝으로 초급 X 곡을 음향 변환(REMIX)해 판정이 바뀌는지 확인합니다.

> [!TIP]
> 연구 코드와 결과는 [`research-v2`](https://github.com/2026-2nd/26-2-3/tree/research-v2) 브랜치에 있습니다. 단계별 상세는 각 폴더의 README를, 결정 기록은 [DECISIONS](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/DECISIONS.md)를 참고합니다.

## ✨ 한눈에 보기

| | |
| --- | --- |
| **질문** | 음악의 음향 특성만으로 ① 춤추기 좋은 곡을 고르고 ② 그중 초급 라인댄스에 맞는 곡을 가려낼 수 있을까? ③ 맞지 않는 곡은 소리를 바꿔 맞게 만들 수 있을까? |
| **데이터** | FMA Medium 5,258곡(1,622명 아티스트)의 15개 음향 특성과 Echo Nest Danceability 라벨. 검증에는 초급·고급 안무용 음악 각 15곡을 사용합니다. |
| **결과 ① 회귀** | 처음 보는 아티스트의 곡 783곡(Test)에서 XGBoost가 **R² 0.659, MAE 0.089**를 기록했습니다. 선형 기준선(R² 0.579)보다 높습니다. |
| **결과 ② 판별** | 같은 음원(PCM 30/30 일치)으로 비교한 결과, 두 모델이 모두 판정한 23곡에서 **System A 60.9%, CNN 34.8%** 가 수집 집단 라벨과 일치했습니다. 이 차이는 통계적으로 유의하지 않습니다(p=0.070). 판정 근거를 설명할 수 있다는 점 등을 함께 고려해 System A를 최종 시스템으로 선정했습니다. |
| **결과 ③ REMIX** | 초급 X 곡 하나는 템포를 5% 낮추자 S가 40.15에서 37.47로 내려가 초급 O로 바뀌었습니다. 다른 곡 하나는 60개 변형 모두 실패했습니다. |
| **주의** | Danceability 점수, S 점수, 실제 사람의 춤 난이도는 서로 다른 개념입니다. 모든 결과는 탐색적 결과입니다([6절](#6-한계-윤리-공정성)). |

## 1. 문제 정의와 동기

### 동기

라인댄스는 여러 사람이 같은 스텝을 반복하는 춤이라, 처음 배우는 사람에게는 **어떤 음악을 고르느냐**가 중요합니다. 템포가 너무 빠르거나 박이 잘 들리지 않는 곡에서는 동작을 박에 맞추기 어렵습니다. 그러나 선곡은 대부분 강사의 경험에 의존합니다. 음악 서비스의 Danceability 점수도 "춤추기 좋은 정도"를 나타낼 뿐, 초급자가 따라 하기 쉬운지를 직접 알려 주지는 않습니다.

### 문제 정의

| 항목 | 내용 |
| --- | --- |
| 과제 1 (지도학습 회귀) | 음향 특성 15개 → Echo Nest Danceability(0~1 연속값) 예측 |
| 과제 2 (규칙 기반 이진 판별) | 1차 통과곡 → 템포·박의 반복성·박 강세로 만든 점수 S → 초급 O / X |
| 과제 3 (응용) | 초급 X 곡에 템포·박·타악기 변환을 적용한 뒤 같은 기준으로 재판정 |
| 평가 지표 | 회귀: MAE, RMSE, R², Spearman / 판별: Accuracy, Balanced Accuracy, Macro F1, 정확 McNemar 검정 |

### 목표

1. 아티스트가 겹치지 않는 분할에서 Danceability를 기준선보다 정확하게 예측하는 모델을 만든다.
2. 문헌(라인댄스 등급 가이드)의 초급 조건을 **설명 가능한 수치 규칙**으로 옮긴다.
3. 같은 입력에서 규칙 기반 시스템(System A)과 CNN을 비교해 최종 시스템을 고른다.
4. 판정이 왜 그렇게 나왔는지 특성 단위로 설명하고, 변환으로 판정이 바뀌는지 확인한다.

### 다루지 않는 것

이 연구는 **음악**의 적합성을 판별합니다. 안무 자체의 난이도를 분류하지 않으며, 사람이 실제로 춤추기 쉬워졌는지도 검증하지 않습니다. "초급 X"는 "고급"이라는 뜻이 아니라 "이 규칙의 초급 조건을 충족하지 않음"이라는 뜻입니다.

### 용어 풀이

| 용어 | 뜻 |
| --- | --- |
| Danceability | FMA 메타데이터에 들어 있는 Echo Nest의 곡 단위 0~1 점수. 이 연구의 회귀 정답(y)입니다. |
| 1차 선별 | 동결된 RandomForest와 XGBoost의 예측이 **둘 다 0.50 초과**인 곡만 통과. 0.50은 자연 경계가 아니라 잠정 운영 기준입니다. |
| S 점수 | 템포(빠를수록 ↑), 박의 반복성(약할수록 ↑), 박 강세 부족도(클수록 ↑)를 참조 곡 대비 백분위로 바꿔 평균한 값(0~100). 높을수록 초급에 부담이 큰 방향입니다. |
| System A | 1차 선별 + 30초 구간의 S 판정을 합친 최종 시스템 `system_a_rf_xgb_s_clip30_v1`. S ≤ 39.90이면 초급 O입니다. |
| 미선별 / 보류 | 1차를 통과하지 못했거나 품질 조건이 맞지 않아 판정하지 않은 상태. 초급 X와 구분합니다. |
| 아티스트 단위 분할 | 같은 아티스트의 곡이 Train과 Test에 나뉘어 들어가지 않게 나눈 것. Test 점수가 처음 보는 아티스트에 대한 성능이 됩니다. |

## 2. 관련 연구와 선행 사례

| 분야 | 선행 연구·사례 | 이 연구에서 쓴 방식 |
| --- | --- | --- |
| 음악 데이터셋 | FMA는 CC 라이선스 음원과 메타데이터, Echo Nest 특성을 함께 공개한 음악 분석용 데이터셋입니다 [1]. | 25,000곡 중 Danceability 라벨과 곡별 라이선스가 있는 5,258곡을 사용 |
| Danceability 라벨 | FMA 메타데이터의 `echonest.csv`에 들어 있는 Echo Nest 곡 단위 점수입니다. | 이 점수를 회귀 정답으로 두되, 실제 춤 난이도와는 구분 |
| 리듬·타격 특징 | 중앙값 필터로 화음 성분과 타격 성분을 분리하는 HPSS 기법 [2] | 추가 특성 `percussive_energy_ratio` 설계의 근거 |
| 라인댄스 등급 | Linedancer 가이드(2017)는 Absolute Beginner·Beginner에 적당한 속도와 강한 4/4 박을 권장하고, BPM 구간별 적용 가능성을 제시합니다 [3]. | S의 세 지표 중 템포를 고른 직접 근거. 가이드의 BPM 구간을 그대로 경계로 쓰지는 않음 |
| 모델 | 트리 앙상블(RandomForest, XGBoost)과 log-mel 스펙트로그램 CNN | 회귀는 RF·XGB 비교, 판별은 규칙 기반 System A와 CNN 비교 |

**이 연구의 차별점:** Danceability를 *예측*하는 데서 끝내지 않습니다. 예측값을 1차 필터로 쓰고, 그 위에 **등급 가이드를 옮긴 설명 가능한 규칙**을 얹어 "초급 라인댄스용 음악"이라는 구체적 쓰임에 연결합니다. 또한 같은 기준으로 음향 변환의 효과까지 확인합니다.

**팀 내 선행 실험(V1):** V1에서는 초급·고급 30곡 분류(정확도 76.7%), 라인댄스·발라드 46곡 분류(89.1%), 리듬 보강 시 예측값 상승(+0.121)을 탐색했습니다. 다만 표본이 작고 집중 가설의 통계적 근거가 부족해, V2의 2단계 구조로 방향을 바꾸었습니다. → [연구 이력](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/RESEARCH_HISTORY.md) · [실험 목록](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/EXPERIMENT_LOG.md)

<details>
<summary><b>📚 참고문헌</b></summary>

1. M. Defferrard, K. Benzi, P. Vandergheynst, X. Bresson, "FMA: A Dataset for Music Analysis," *ISMIR*, 2017. https://github.com/mdeff/fma
2. D. FitzGerald, "Harmonic/Percussive Separation Using Median Filtering," *DAFx-10*, 2010. https://dafx10.iem.at/papers/DerryFitzGerald_DAFx10_P15.pdf
3. Linedancer Magazine, *Guide to Line Dance Level Definitions*, July 2017. https://www.linedancermagazine.com/levels.php

</details>

## 3. 데이터

### 출처

| 데이터 | 출처 | 수집일 | 라이선스·사용 범위 |
| --- | --- | --- | --- |
| FMA Medium 음원 | https://os.unil.cloud.switch.ch/fma/fma_medium.zip | 2026-11-10 | 곡별 Creative Commons. 곡별 라이선스가 비어 있는 22곡은 제외 |
| FMA 메타데이터·Echo Nest 라벨 | https://os.unil.cloud.switch.ch/fma/fma_metadata.zip (`tracks.csv`, `echonest.csv`) | 2026-11-10 | CC BY 4.0 |
| 초급·고급 안무용 음악 각 15곡 | 팀이 수집한 음원 | — | 검증 전용. 재배포 조건 미확인으로 비공개 |
| 일반 음악 61곡 (댄스 25·힙합/R&B 15·발라드 21) | 팀이 수집한 음원 | — | 정답 없는 탐색적 적용 전용. 비공개 |
| Linedancer 등급 가이드 | https://www.linedancermagazine.com/levels.php | — | 기준 설계 참고 문헌. PDF는 재배포하지 않음 |

### 전처리

- FMA Medium MP3 25,000개를 메타데이터와 `track_id`로 연결해 후보 5,281곡을 만들었습니다. 라이선스 누락 22곡과 오류 1곡을 빼고 **5,258곡**을 확정했습니다.
- FFmpeg로 mono 22,050 Hz float32 PCM으로 디코딩하고 최대 30초를 사용합니다. 25초 미만, 디코딩 오류, 거의 무음인 파일은 제외했습니다. 음량 정규화는 하지 않습니다.
- 같은 PCM 바이트의 SHA-256이 같으면 중복으로 처리했습니다.
- 결측은 BPM 142곡, 박 규칙성 152곡입니다. 0으로 채우지 않고 결측 표시 열 2개를 추가했습니다. RF·Ridge는 Train fold 중앙값으로 대체하고, XGBoost는 결측 분기를 사용합니다.
- **분할:** 아티스트 단위로 Train 3,678 / Validation 797 / Test 783(약 70/15/15, seed 42)으로 고정했습니다. 분할 사이에 겹치는 아티스트는 0명입니다. EDA와 기준값 탐색은 Train에서만 했고, Test는 최종 평가에 한 번만 사용했습니다.

### 특성 선택

| 단계 | 특성 | 고른 이유 |
| --- | --- | --- |
| 1차 회귀 (15개) | 템포·박 규칙성·onset 밀도·onset 강도·RMS 평균/표준편차·저역 비율·스펙트럼 중심/대역폭/롤오프·영교차율·평탄도·MFCC2 (기존 13개) + **타격 성분 에너지 비율**, **박자 선명도** (추가 2개) | 리듬·에너지·음색을 고르게 포함합니다. 추가 2개는 HPSS [2]와 onset 자기상관에 근거해 박·타악기 정보를 보강합니다. |
| 2차 S (3개) | `tempo_bpm`, `pulse_clarity`, `onbeat_support_deficit` | 가이드의 초급 조건(적당한 속도, 강한 박)에 대응하는 세 관점입니다(속도 부담, 박의 반복성, 박 강세 지원). |

EDA에서는 `onset_strength_mean`과 Danceability의 상관이 가장 컸습니다(Pearson r=0.650, Spearman ρ=0.717). 반면 BPM은 거의 무관했습니다(r=−0.076). 템포는 회귀 중요도 7위이지만, 중요도 순위가 아니라 **가이드의 초급 속도 조건에 직접 대응한다는 이유**로 S에 넣었습니다. → [특성 정의](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/features.md) · [EDA 보고서](https://github.com/2026-2nd/26-2-3/blob/research-v2/01_eda/EDA_report.md) · [S 특성 선택 근거](https://github.com/2026-2nd/26-2-3/blob/research-v2/03_classification/difficulty_rules/docs/FEATURE_SELECTION_RATIONALE.md)

## 4. 방법

```mermaid
flowchart LR
    A["FMA 5,258곡<br/>15개 음향 특성"] --> B["① 회귀<br/>Ridge · RF · XGBoost"]
    B --> C{"RF·XGB 예측<br/>둘 다 > 0.50?"}
    C -- 아니오 --> N["미선별"]
    C -- 예 --> D["② 30초 PCM에서<br/>3특성 추출 → S"]
    D --> E{"S ≤ 39.90?"}
    E -- 예 --> O["초급 O"]
    E -- 아니오 --> X["초급 X"]
    X --> R["③ REMIX<br/>템포·박·타악기 변환"]
    R --> D
```
<sub>그림 1. System A의 판정 흐름. 모델·참조 분포·경계는 검증 전에 동결하고 다시 조정하지 않습니다.</sub>

| 단계 | 설계 | 상세 |
| --- | --- | --- |
| ① 회귀 | Train 안에서 `GroupKFold(5, artist)` + RandomizedSearch 20회로 튜닝 → Validation으로 모델 선택 → Train+Validation 재학습 → Test 1회 평가 | [02_modeling/regression](https://github.com/2026-2nd/26-2-3/tree/research-v2/02_modeling/regression) |
| ② S 판별 | Train 782곡을 고정 참조로 삼아 특성별 ECDF 백분위 P를 구하고 `S = (P_tempo + 100 − P_pulse + P_deficit) / 3`을 계산. 경계는 참조 S의 1/3 분위수 | [03_classification](https://github.com/2026-2nd/26-2-3/tree/research-v2/03_classification) |
| 비교 모델 | S 규칙 라벨로 학습한 log-mel CNN(Train 782 · Validation 117곡), P(O) ≥ 0.5 → O. GRU·MLP는 보조 실험 | [02_modeling/cnn](https://github.com/2026-2nd/26-2-3/tree/research-v2/02_modeling/cnn) |
| 검증 | 초급·고급 안무용 음악 각 15곡을 같은 PCM으로 두 시스템에 입력하고, 수집 집단 라벨(초급=O, 고급=X)과 비교 | [04_validation](https://github.com/2026-2nd/26-2-3/tree/research-v2/04_validation) |
| ③ REMIX | 1차 통과·초급 X 곡에 템포(0.80~1.00배) × 킥 보강(4단계) × 타악기 강조(3단계) = 곡당 60개 변형을 적용하고, 가장 적게 바꾼 성공 변형을 고름(실행 전 규칙 고정) | [05_remix](https://github.com/2026-2nd/26-2-3/tree/research-v2/05_remix) |

## 5. 결과

### 5.1 Danceability 회귀 (Test 783곡, 처음 보는 아티스트)

<sub>표 1. 모델별 Test 성능 (2026-12-02, Python 3.12.3)</sub>

| 모델 | MAE ↓ | RMSE ↓ | R² ↑ | Spearman ↑ |
| --- | ---: | ---: | ---: | ---: |
| 중앙값 기준선 | 0.1604 | 0.1931 | −0.008 | — |
| Ridge | 0.0985 | 0.1248 | 0.579 | 0.803 |
| RandomForest | 0.0904 | 0.1131 | 0.654 | 0.806 |
| **XGBoost** | **0.0892** | **0.1123** | **0.659** | **0.808** |

> **읽는 법:** XGBoost는 0~1 점수를 평균 약 0.09 차이로 예측하고, 실제 점수 변동의 약 66%를 설명합니다. 두 트리 모델 모두 `onset_strength_mean`(RF 0.52, XGB 0.44)을 가장 중요하게 썼고, `rms_std`와 `beat_clarity`가 뒤를 이었습니다. RF는 Train과 Validation의 RMSE 차이(0.078 대 0.122)가 커서 과적합 경향이 있습니다.

전체 5,258곡을 아티스트 5-fold 교차예측(OOF)했을 때 **2,270곡(43.2%)** 이 1차를 통과했습니다. 실제 점수 > 0.50 기준 정밀도는 0.828, 재현율은 0.756입니다.

### 5.2 최종 시스템 선정: System A vs CNN (같은 PCM 30곡)

<sub>표 2. 초급·고급 안무용 음악 30곡의 판정 결과. 정답은 수집 폴더 라벨(대리 정답)입니다.</sub>

| 지표 | System A | CNN |
| --- | ---: | ---: |
| 전체 30곡 중 라벨 일치 | 14/30 (46.7%) | 11/30 (36.7%) |
| 판정 가능률 | 23/30 (76.7%) | 30/30 (100%) |
| 공통 판정 23곡 Accuracy | **60.9%** | 34.8% |
| 공통 판정 23곡 Balanced Accuracy | **60.8%** | 33.1% |
| 공통 판정 23곡 Macro F1 | **0.606** | 0.328 |

<p align="center"><img src="https://github.com/2026-2nd/26-2-3/raw/research-v2/04_validation/system_comparison/figures/paired30.svg" alt="동일 PCM 30곡 및 공통 23곡 비교" width="80%"></p>
<sub>그림 2. 같은 PCM 30곡과 공통 판정 23곡에서 두 시스템의 비교. 원본 MP3와 분석 PCM의 해시가 30/30 일치합니다.</sub>

> **읽는 법:** 공통 23곡 중 A만 맞힌 곡이 7곡, CNN만 맞힌 곡이 1곡입니다. 정확 McNemar 검정은 **p=0.070**으로 5% 수준에서 유의하지 않습니다. 따라서 "A가 더 정확하다"고 단정하지 않습니다. 대신 ① 같은 입력에서 정분류가 더 많았고, ② S의 세 특성으로 판정 이유를 설명할 수 있으며, ③ REMIX와 같은 기준으로 이어진다는 점을 근거로 **System A를 최종 활용 시스템으로 선정**했습니다. CNN은 모든 곡을 판정할 수 있다는 장점이 있어 비교 모델로 남겼습니다.

### 5.3 REMIX 응용 (초급 X 곡 2곡 × 60개 변형)

<sub>표 3. 변환 전후 System A 판정. 공식 CLI로 재판정해 결과가 일치함을 확인했습니다.</sub>

| 후보 | 원곡 S | 성공 변형 | 선택 변형 | 변형 후 S | 결과 |
| --- | ---: | ---: | --- | ---: | --- |
| A (Rock) | 40.15 (X) | 48/60 | 템포 0.95배만 | 37.47 | **초급 O** |
| B (Hip-Hop) | 54.09 (X) | 0/60 | — | 최저 42.84 | 실패 |

<p align="center"><img src="https://github.com/2026-2nd/26-2-3/raw/research-v2/05_remix/figures/04_candidate_a_before_after.png" alt="후보 A 변환 전후 특성" width="80%"></p>
<sub>그림 3. 후보 A의 변환 전후 세 특성 변화.</sub>

> **읽는 법:** 후보 A는 경계 바로 위의 곡이라 템포를 5%(113.5 → 108.0 BPM)만 낮춰도 O가 되었습니다. 성공한 48개 변형은 모두 템포를 바꾼 경우였고, 킥 보강과 타악기 강조만으로는 성공하지 못했습니다. 후보 B는 느리게 할수록 1차 Danceability 예측이 떨어져 1차에서 탈락했습니다. **초급화와 "춤추기 좋은 곡" 조건 사이에 상충 관계**가 있음을 보여 줍니다.

### 5.4 일반 음악 61곡 사전 판정 (정답 없음)

System A는 61곡 중 41곡을 판정했습니다(초급 O 17곡, X 24곡). 발라드는 21곡 중 19곡이 1차에서 미선별되었습니다. 정답 라벨이 없으므로 정확도로 해석하지 않습니다. 청중이 직접 판단하는 5곡 비교 실험은 진행 예정입니다. → [61곡 결과](https://github.com/2026-2nd/26-2-3/blob/research-v2/04_validation/system_a_clip30/README.md)

## 6. 한계, 윤리, 공정성

### 결과 해석의 한계

- **대리 정답:** 검증 30곡의 라벨은 "초급 안무에 쓰인 음악 / 고급 안무에 쓰인 음악"이라는 수집 폴더 라벨입니다. 고급 안무용 음악도 초급에 맞을 수 있으므로 사람이 검증한 음악 난이도 정답이 아닙니다.
- **표본 크기와 독립성:** 30곡은 V1 연구에서 이미 본 곡이라 완전한 블라인드 Test가 아닙니다. 23곡 공통 표본은 System A의 선별 조건으로 정해진 부분집합이므로 모집단으로 일반화하지 않습니다.
- **잠정 기준:** 0.50(1차)과 39.90(S)은 데이터에서 발견된 자연 경계가 아니라 팀이 정한 운영 기준입니다. S의 동일 가중치와 방향도 팀의 가정입니다.
- **템포 추정 오류:** 자동 BPM이 절반이나 두 배로 잡히는 경우가 있어 S에 큰 영향을 줍니다(REMIX 후보 B에서 확인).
- **REMIX:** S가 바뀌었다고 실제로 춤추기 쉬워진 것은 아닙니다. 변환에 따른 음질 저하와 청취 평가는 아직 하지 않았습니다. 사례도 2곡뿐입니다.

### 공정성

- **장르 편향:** 같은 0.50 기준을 적용해도 1차 통과율이 Hip-Hop 84.5%, Electronic 72.6%, Rock 21.2%, Classical 4.6%로 크게 다릅니다. 따라서 이 시스템을 선곡에 쓰면 특정 장르가 체계적으로 배제될 수 있습니다. 장르별 기준을 따로 두지 않았으며, 이 차이를 결과에 함께 보고합니다. → [장르별 선정 비율](https://github.com/2026-2nd/26-2-3/blob/research-v2/02_modeling/regression/figures/05_genre_selection_rate.png)
- **데이터 범위의 편향:** FMA는 라이선스 공개 음원 위주라, 상업 음악이나 다른 문화권 음악에는 결과를 그대로 일반화하기 어렵습니다.
- **오용 방지:** 판정 결과는 선곡을 돕는 참고 정보입니다. 특정 음악이나 학습자의 수준을 평가하는 근거로 쓰지 않도록 판정 이유(S의 세 백분위)를 함께 제공합니다.

### 윤리와 저작권

- **저작권:** 원본·변형 음원, 원본 ZIP, 모델 바이너리, 곡별 식별 정보는 저장소에 올리지 않습니다. 리믹스는 2차 저작물이므로 **변경 금지(ND) 라이선스 곡은 REMIX 대상에서 제외**했습니다.
- **개인정보:** 청중 참여 실험의 개인별 응답은 공개하지 않고 비식별 집계만 보고합니다. 청중 의견도 객관적 정답으로 가정하지 않습니다.
- **재현성과 투명성:** 모든 실행에 입력·모델 해시, 분할, 환경, 명령을 기록했습니다. 낮은 성능과 실패 사례(CNN, 후보 B)도 숨기지 않고 보존합니다. AI 도구의 사용 범위는 [AGENTS.md](https://github.com/2026-2nd/26-2-3/blob/research-v2/AGENTS.md)에 기록했습니다.

## 7. 저장소 구성

<details>
<summary><b>📁 디렉터리 구조 펼치기 (research-v2)</b></summary>

```text
26-2-3/
├── README.md · README_v2.md · AGENTS.md · ARCHITECTURE.md
├── 01_eda/                 # FMA EDA (Train 3,678곡 한정), 보고서·집계·그림
├── 02_modeling/
│   ├── regression/         # Ridge · RF · XGBoost 회귀, 1차 선별
│   └── cnn/                # log-mel CNN 비교 모델
├── 03_classification/      # S 기준식, 3특성 추출기, 초급 O/X 판정
├── 04_validation/          # 30곡 비교, 최종 시스템 선정, 일반 음악 61곡
├── 05_remix/               # 음향 변환 전후 재판정
├── integration/            # System A 통합 실행 (predict_clip30.py)
├── data/ · configs/        # 공통 입력 경로, 고정 실험 조건
├── docs/                   # 데이터 출처, 계약, 결정, 연구 이력, 공개 범위
└── reports/                # 제안서 · 최종 보고서 · 발표
```

</details>

## 8. 실행 환경과 시작 방법

| 항목 | 내용 |
| --- | --- |
| Python | 3.12 (회귀·REMIX: Linux 3.12.3, System A 30곡 평가: Windows 11 3.12.10) |
| 회귀·판별 | scikit-learn, xgboost, numpy, pandas, scipy |
| CNN | torch 2.5.1, librosa 0.11.0, soundfile 0.13.1 ([requirements](https://github.com/2026-2nd/26-2-3/blob/research-v2/02_modeling/cnn/requirements.txt)) |
| 오디오 디코딩 | FFmpeg / ffprobe (별도 설치) |
| seed | 42 |

```powershell
git clone -b research-v2 https://github.com/2026-2nd/26-2-3.git
cd 26-2-3
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r 02_modeling/regression/requirements.txt
python 02_modeling/regression/train_rf_xgb_fixed050.py   # 학습·평가·1차 선별
python 02_modeling/regression/plot_rf_xgb_fixed050.py    # 그래프 8개
```

> [!WARNING]
> 입력 CSV, 음원, 모델 파일은 공개 범위 검토 전이라 저장소에 없습니다. 팀 내부 자료를 `local_inputs/` 또는 각 단계의 `local_only/`에 두어야 전체를 실행할 수 있습니다. 단계별 명령과 필요한 입력은 각 폴더 README에 있습니다. [설치 안내](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/SETUP_GUIDE.md) · [공개 범위](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/UPLOAD_SCOPE.md)

## 9. 협업

목적별 브랜치에서 작업하고, 팀원이 직접 PR을 만들고 검토·병합합니다. `main`에는 직접 push하지 않습니다. 미채택 실험도 삭제하지 않고 연구 이력에 남깁니다. → [협업 규칙](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/COLLABORATION.md) · [결정 사항](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/DECISIONS.md) · [진행 상태](https://github.com/2026-2nd/26-2-3/blob/research-v2/docs/PROJECT_STATUS.md)

---

<p align="center"><sub>Ajou University · Machine Learning Basics · Team 3 · 2026 Fall</sub></p>
