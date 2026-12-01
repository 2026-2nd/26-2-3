# 프로젝트 구조와 구성 요소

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

## 2026-12-01 PR #4 병합 이후

외부 분포·추천은 PR #4로 병합 완료. feature/linedance-classification은 그 병합 커밋에서 시작한다. experiments/linedance/src/audit_input_archives.py는 제공 원본 ZIP의 사전 검증 전용 신규 도구이다. 결과는 experiments/linedance/results/input_archive_audit.json에 집계 형태로 보존한다. 원본 Sprint 분류 코드·manifest·고정 fold는 아직 이관하지 못했다. [LINEDANCE_CLASSIFICATION](docs/LINEDANCE_CLASSIFICATION.md) 참조.
