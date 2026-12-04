# 프로젝트 구조와 구성 요소

기준일: 2026-12-04. PR #19 병합 및 Issue #9 종료 이후의 Research V2 현황. 기준 커밋: `019e01e7b7ff8f8a5d107c6a28e218cd11a27f24`.

## 1. 최종 실행 구조

최종 활용 시스템은 `system_a_rf_xgb_s_clip30_v1`이다. 공식 진입점은 [integration/predict_clip30.py](integration/predict_clip30.py), 상세 계약은 [30초 통합 안내](integration/README_clip30.md)이다. `integration/predict.py`는 이전 전곡 방식으로 보존한다.

~~~mermaid
flowchart TD
    A[전곡 또는 기존 클립] --> B[22,050 Hz 모노 PCM 25~30초]
    B --> C[15 음향 특성과 결측 표시 2개]
    C --> D[동결 RF 및 XGBoost]
    D --> E{두 예측 모두 0.50 초과}
    E -- 아니오 --> N[미선별]
    E -- 예 --> F[동일 PCM의 3개 S 특성]
    F --> G{PCM 및 품질 조건 충족}
    G -- 아니오 --> H[보류]
    G -- 예 --> I[Train 782곡 ECDF 및 S 계산]
    I --> J{S가 고정 경계 이하}
    J -- 예 --> O[초급 O]
    J -- 아니오 --> X[초급 X]
    X --> R[REMIX 후보 평가]
    R --> B
    B --> L[직접 비교 경로 log-mel 128 x 1288]
    L --> M[동결 CNN]
    M --> Q[확률 0.5 기준 O 또는 X]
~~~

디코딩 실패·25초 미만·유효하지 않은 입력 등은 별도 보류 대상이다. CNN은 A의 하위 모듈이 아니라 동일 음원에 적용하는 비교 모델이며 GRU·MLP는 보조 실험이다.

## 2. 데이터 및 모델 계약

| 항목 | 확정된 값 |
| --- | --- |
| FMA 회귀 | 5,258곡, Echo Nest Danceability, 아티스트 고정 Train 3,678/Validation 797/Test 783, seed 42 |
| 신호 | mono 22,050 Hz, 25~30초. 전곡은 전체 디코딩 길이 D에서 max(0, floor(D/2)-15)초부터 최대 30초, 클립은 처음부터 |
| 회귀 특성 | 15개 특성과 tempo_missing·regularity_missing 2개. 기존 결측 처리 및 특성 순서 유지 |
| 1차 | `rf_xgb_fixed050_v1`, RF >0.50 AND XGB >0.50, 반올림 전 값 |
| S 특성 | tempo_bpm, pulse_clarity, onbeat_support_deficit. S의 pulse_clarity와 회귀 beat_clarity는 별개 |
| 품질 | 같은 PCM 및 구간, 검출 박 ≥17, 규칙적 간격 비율 ≥0.85, 큰 간격 이탈 비율 ≤0.04, 유한 특성 |
| S | Train 782곡의 포함형 ECDF 백분위. S=(P_tempo+100-P_pulse+P_deficit)/3 |
| 판정 | S ≤39.89769820971866이면 O, 초과하면 X. 미선별·보류는 빈 라벨 |
| CNN | 128×1288 log-mel, Hann 2048/hop512, center=false, Train-only Mel별 정규화, P(O)≥0.5 |
| 버전·해시 | [기존 공통 계약](integration/system_a_contract.json), [clip30 계약](integration/system_a_clip30_contract.json), [동결 보정](03_classification/difficulty_rules/clip30/calibration_30s.json) |

17박은 잠정 기술 품질 조건이며 S 경계는 Train 참조 S의 1/3 분위수이다. 실제 사람의 난이도 경계가 아니다. S 참조는 901곡 중 품질 통과 Train 782곡만 사용한다. CNN 개발 분할은 782 Train 및 117 Validation이다.

## 3. 최신 저장소 탐색 경로

| 경로 | 역할 |
| --- | --- |
| [01_eda/](01_eda/) | Train-only EDA 및 집계 |
| [02_modeling/regression/](02_modeling/regression/) | RF·XGB 회귀 및 OOF |
| [02_modeling/cnn/](02_modeling/cnn/) | CNN 학습 및 추론 |
| [03_classification/difficulty_rules/](03_classification/difficulty_rules/) | 이전 전곡 S |
| [03_classification/difficulty_rules/clip30/](03_classification/difficulty_rules/clip30/) | 30초 추출 및 동결 S |
| [integration/](integration/) | 최종 System A, 이전 A, 입력 준비 및 테스트 |
| [04_validation/system_a/](04_validation/system_a/) | A 30곡 평가 |
| [04_validation/system_a_clip30/](04_validation/system_a_clip30/) | A 61곡 탐색 |
| [04_validation/system_b_clip30/](04_validation/system_b_clip30/) | B 61곡, GRU·MLP 보조 모델 및 학습 기록 |
| [04_validation/system_comparison/](04_validation/system_comparison/) | 동일 PCM 30곡 집계 및 채택 결정 |
| [05_remix/](05_remix/) | 동결 A 변환 비교 |
| [docs/](docs/) | 방법론, 결정 및 실행 기록 |
| [reports/](reports/) | 보고서·발표 자료 보관 경로 |

## 4. 공개 범위와 기존 경로 보존

공개 저장소에는 코드·계약·비식별 집계·검증 문서를 둔다. 원음/변형 음원, 모델 바이너리, 곡별 특성·예측·원본 및 PCM 대응표, 참조 CSV, 감사 로그는 지정된 Git 제외 경로에 공급한다. 공개 파일 전체 해시는 재현 계약을 확인하기 위한 기록이며 곡별 식별 매핑을 공개하지 않는다.

기존 루트 data, src, notebooks, models, results, figures, experiments/linedance 등의 상대경로를 보존한다. 코드나 모델 계약의 해시를 깨는 단순 이동을 하지 않는다.

## 5. 이전 구조 문서 (이력)

아래는 원래 프로젝트 구조 기록이다. 현재 실행 구조와 진행 상태는 위 1~4절을 우선한다.

## 현재 반영 범위

EDA와 프로젝트 구조는 PR #1·#2로 병합했다. 모델링 브랜치는 원본 FMA 학습·해석·검증 코드 및 기존 비식별 집계표를 반영한다. 추천·분류·변형 코드와 데이터는 후속 브랜치에서 원본과 대조하여 반영한다.

| 실제 EDA 경로 | 역할 |
| --- | --- |
| data/original/data/pipeline/ | 기존 13특성 확보·추출·검증 및 EDA |
| src/acquire_audio.py | 음원 확보 |
| src/extract_features_15.py | 기존 특성 + 두 확장 특성 추출 |
| src/audit_audio_features.py | 특성 감사 |
| docs/EDA.md, docs/features.md | 기존 방법론과 검증 기록 |

## 목표 구조와 책임

| 경로 | 관리 내용 |
| --- | --- |
| configs/ | 기존 실험의 고정 조건 기록. 현재 코드는 이 JSON을 자동으로 읽지 않는다. |
| data/original/ | 기존 FMA 13특성 연구와 상대경로 보존 |
| data/external/, data/processed/ | 승인된 외부 및 가공 입력; 필요 시 로컬에서 공급 |
| src/ | FMA 수집·특성 추출·모델링·외부 비교·추천 |
| models/ | 학습 모델 위치 및 버전 안내 |
| notebooks/ | 단계별 실행 및 결과 확인용 노트북 |
| results/, figures/ | 원본과 추적 가능한 결과표 및 그래프 |
| experiments/linedance/ | 최신 Sprint의 독립 프로젝트 루트 |
| docs/ | 연구·협업·실험 공통 기준 |
| tests/ | 데이터·경로·재현 검증 |
| reports/ | 공개 범위를 검토한 제안서·최종 보고서·발표 |

기존 FMA 루트 상대경로와 Sprint 내부 상대경로를 먼저 보존한다. 중복 추출기나 모델을 단순히 제거하거나 옮겨 실행 경로를 깨뜨리지 않는다.

## 데이터 흐름과 연결 계약

FMA 원본 → 13특성 및 15특성 CSV → track_id로 고정 split 결합 → Train 전처리 및 학습 → Validation으로 설정 선택 → Test 평가 → 모델 동결.

응용 실험은 제공 음원 → 중앙 구간 30초 → 동일 특성 추출 → 집단 비교/분류 → 리듬 보강 → 다시 특성 추출 → 동결 모델 예측값 비교 순서로 연결한다.

- 데이터와 모델: track_id, feature 순서·정의, target, 모델 파일의 해시와 의존성을 관리.
- 음원과 특성: 곡 ID, 입력 파일 해시, 분석 구간, 추출 코드 버전을 연결.
- 실험과 보고서: 평가셋, 표본 수, 지표, 실행 기록, 코드 커밋, 데이터 버전, 제한 사항을 연결.

공통 기준은 docs/CONTRACTS.md를 따른다. 후속 실험의 실제 파일 위치 및 명령은 각 작업 브랜치에서 갱신한다.

FMA 모델링 진입점과 재현 범위는 [docs/FMA_MODELING.md](docs/FMA_MODELING.md)를 참조한다.

## 2026-12-01 반영 현황 추가

FMA 회귀 코드와 집계표는 PR #3 병합 완료. 외부 수집·매칭·분포 검정·척도 비교·추천·구간 민감도 원본 코드 8개는 루트 src/에 이관하며, 기존 데이터와 모델 경로를 유지한다. 공개 집계표만으로 실행하는 별도 요약 노트북을 추가한다. 전체 재실행에 필요한 입력 및 공개 범위는 [LINEDANCE_REFERENCE](docs/LINEDANCE_REFERENCE.md)를 따른다.

[설치 및 실행](docs/SETUP_GUIDE.md) · [연구 이력](docs/RESEARCH_HISTORY.md) · [실험 등록](docs/EXPERIMENT_LOG.md)
