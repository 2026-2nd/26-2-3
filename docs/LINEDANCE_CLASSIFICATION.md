# 라인댄스 분류 통합 준비 및 입력 검증

## 현재 상태

2026-12-01: PR #4 병합 커밋 `9a3b69aca184b6480c9833c1461e4f1c6fe8c39e`에서 feature/linedance-classification 브랜치를 시작했다. 이번 작업은 원본 Sprint 모델링 코드의 이관이 아니라 제공 음원의 사전 검증이다. 원본 실험 설정이나 결과를 변경하지 않는다.

## 기존 기록 (새로 재현한 결과 아님)

기준: 병합된 README.md, docs/CONTRACTS.md 및 docs/EXPERIMENT_LOG.md의 E08/E09. 실제 원본 Sprint 코드, 고정 fold, 정확한 7개 피처 목록, OOF 예측, 모델 파라미터와 원본 결과 파일은 현재 세션에서 접근되지 않는다.

| 비교 | 모델 | 정확도 | ROC-AUC |
| --- | --- | ---: | ---: |
| 초급 vs 고급 (30곡) | Logistic Regression | 76.7% | 0.853 |
| 초급 vs 고급 (30곡) | Random Forest | 76.7% | 0.800 |
| 라인댄스 vs 발라드 (46곡) | Logistic Regression | 89.1% | 0.942 |

5-fold CV의 기존 기록이다. 집단 라벨은 임시 수집 라벨이며 실제 안무 난이도를 보증하지 않는다. 표본 규모·장르·수집 방식의 교란 가능성이 있고 독립 테스트 성능이 아니다. F1, 피처 중요도 수치, OOF 예측 및 모델 설정을 추측해 보충하지 않는다.

## 93곡 음원 입력 사전 검증

제공된 6개 원본 음원 ZIP(초급 15, 고급 원본 15, 기타 라인댄스 15, 발라드 16, 댄스·아이돌 16, 힙합 16)을 읽기 전용으로 검사했다. 고급 전처리본 ZIP(15 WAV와 전처리 로그)은 별도 자료이며 중복 합산하지 않았다. 실제 Sprint가 고급 원본과 전처리본 중 무엇을 사용했는지는 manifest 미확보로 미확인이다. 새 분할이나 ID는 만들지 않았다.

- ZIP의 오디오 멤버 전체 읽기(CRC 검사), FFmpeg 첫 오디오 스트림 전체 디코딩(`-xerror -err_detect explode`).
- 디코딩된 오디오 93/93, 읽기/디코딩 오류 0, 30초 미만 0.
- 원래 인코딩 바이트 SHA-256 및 22,050 Hz mono signed 16-bit little-endian PCM SHA-256 기준 각각 정확 중복 초과 행 0. 이는 재인코딩/편집/유사 녹음의 음향 지문 기반 중복 검사 또는 아티스트 중복 검사가 아니다.
- 실행 환경 Python 3.13.5, FFmpeg 7.1.5-0+deb13u1, Linux, worker 4. 실행 종료 코드 0.
- `python -m py_compile` 통과. 합성 1초 WAV와 손상 바이트를 사용한 로컬 검증에서 정상 디코딩, 동일 데이터 해시, 중복 초과 수 계산, 30초 미만·손상 음원·누락 ZIP 감지 및 실패 상태 확인. 합성 검증은 기존 분류 학습에 사용하지 않았다.

새 진단 코드: [audit_input_archives.py](../experiments/linedance/src/audit_input_archives.py), 로컬 검증 코드 Git blob SHA-1: `c5b570837a93c09fd75d0f484b00169b661c6ac7`. [비식별 집계 결과](../experiments/linedance/results/input_archive_audit.json)는 이번 실제 실행 출력의 수치를 기록한다. 곡명/파일명/개별 해시/원본 음원 및 비공개 경로는 공개하지 않는다.

### 재실행 방법

로컬에 허용된 ZIP을 보관하고, 아래 경로는 실제 로컬 파일로 바꾸어 실행한다. FFmpeg가 PATH에 있어야 하며 Python 표준 라이브러리만 추가로 사용한다. 저장소 루트에서:

```powershell
python experiments/linedance/src/audit_input_archives.py --beginner local_inputs/beginner.zip --advanced local_inputs/advanced_original.zip --line-other local_inputs/line_other.zip --ballad local_inputs/ballad.zip --idol-dance local_inputs/idol_dance.zip --hiphop local_inputs/hiphop.zip --workers 4
```

정상 종료 0은 입력 사전 점검 통과를 의미한다. 이 스크립트는 원래 중앙 30초 특성 추출과 분류 모델링을 대체하지 않으며 30초 이상 길이와 정확 중복 검사만으로 유효한 음악·원본 ID 일치·라벨 정확성을 보장하지 않는다. Windows 실행은 아직 별도 검증하지 않았다.

## 원본 분류 이관 완료 조건

1. 원본 Sprint의 prepare_data.py, extract_features_15.py, run_models.py와 실제 입력 manifest/특성 캐시, 7개 리듬 피처, 5-fold 정의, OOF 예측·평가지표를 대조한다.
2. 기존 동일 ID와 전처리/모델 설정을 확인하고 각 학습 fold 내 전처리 적합 여부와 데이터 누출을 점검한다.
3. 기존 결과를 유지한 별도 복사본에서 재실행하고 정확도/F1/ROC-AUC를 원본과 대조한다.
4. 코드와 공개 가능한 집계표만 이관한다. 원본 접근이 안 되는 상태에서는 분류 통합을 완료로 표시하지 않는다.

자료 수집을 재개하거나 사용자에게 과거 원본을 다시 찾도록 요청하지 않는다. 현재 단계는 준비 커밋이며 E08/E09 완료 PR은 보류한다.
