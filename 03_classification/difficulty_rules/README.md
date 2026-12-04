# 기존 S 기준·전체 음원 3특성 추출·초급 이진 판정

초급/초급X 기준 명세, 세 음향 특성 추출기, 고정 S 계산 및 이진 판정 실행기를 제공한다. 기존 RF·XGBoost 예측 CSV를 입력으로 받아 규칙 라벨을 덧붙인다.

> **30초 음원용 별도 버전:** [clip30/README.md](clip30/README.md)를 사용한다. 세 특성의 계산식과 동일 가중치 S는 유지하되 최소 박 수를 17개로 정하고, Train의 30초 특성으로 참조 분포와 초급 경계를 별도 교정·동결했다. 아래 내용과 기존 실행기는 `legacy_full_audio` 버전으로 보존한다. 두 버전의 참조·라벨·모델 결과를 섞지 않는다.

| 내용 | 문서·코드 |
|---|---|
| 초급/초급X 기준 | [CRITERIA.md](specification/CRITERIA.md), [rule_config.json](specification/rule_config.json) |
| 세 특성을 선택한 근거, PDF·기존 모델 결과와의 연결 | [FEATURE_SELECTION_RATIONALE.md](docs/FEATURE_SELECTION_RATIONALE.md) |
| 기존 15특성과 차이, 추출 정의·사용법 | [FEATURE_EXTRACTION.md](docs/FEATURE_EXTRACTION.md) |
| 음원 추출 진입점 | [extract_features.py](extract_features.py) |
| S 계산 및 판정 진입점 | [classify_difficulty.py](classify_difficulty.py) |
| S 계산 함수 | [difficulty_scoring.py](difficulty_scoring.py) |
| 예측 CSV 연결·실행·출력 계약 | [SCORING.md](docs/SCORING.md) |
| 계산 재현·추가 구현 검증 | [SCORING_VALIDATION.md](docs/SCORING_VALIDATION.md) |
| 추출 함수 | [feature_extraction.py](feature_extraction.py) |
| 검증 범위와 결과 | [VALIDATION.md](docs/VALIDATION.md) |
| 원본 근거 | [SOURCE_PROVENANCE.json](docs/SOURCE_PROVENANCE.json) |

## 핵심 계약

- `tempo_bpm`은 기존 15특성에 포함되지만, 현재 30초 특성을 과거 전체 음원 S에 자동 대체하지 않는다.
- `pulse_clarity`, `onbeat_support_deficit`는 기존 15특성에 없는 별도 지표다. `beat_clarity`는 `pulse_clarity`의 별명이 아니다.
- 추출은 전체 파일·22,050Hz·모노·기존 알고리즘으로 수행한다. **97개 미만 검출 박은 기존 규칙대로 보류**하므로 일반적인 30초 클립에 일괄 라벨을 보장하지 않는다.
- S 계산은 고정 참조 801곡과 기존 초급 경계 **40.31072270772645**를 사용한다. 초과하면 초급X다.
- 추출 결과와 기존 회귀 예측을 연결하는 S 계산·라벨링 코드가 추가되었다. RF·XGBoost·CNN의 학습/추론은 수행하지 않는다. 실행 코드는 Python 3.9 이상 표준 라이브러리만 사용하고, 음원 추출 환경은 아래의 기존 Python 3.12 조건을 따른다.

## 실행

Python 3.12와 PATH상의 FFmpeg가 필요하다. 별도 가상환경에서 아래 의존성을 설치한다.

```powershell
python -m pip install -r 03_classification/difficulty_rules/requirements-extraction.txt
python 03_classification/difficulty_rules/extract_features.py --manifest 03_classification/difficulty_rules/local_only/audio_manifest.csv --output 03_classification/difficulty_rules/local_only/features_run01.csv --audit 03_classification/difficulty_rules/local_only/audit_run01.json
```

manifest는 `track_id,audio_path` 두 열이며 상대 음원 경로는 manifest 위치를 기준으로 한다. [가상 경로 예시](examples/audio_manifest.example.csv)를 참고해 실제 로컬 경로로 작성한다. 출력 파일이 이미 있으면 중단한다.

규칙의 고정 기준표는 팀 내부 공유본의 `reference_801.csv`이며 공개 Git에는 포함하지 않는다. 사용할 때 `specification/local_only/`에 두거나 자신의 코드에서 경로를 지정한다. 모델 파일·원음·곡별 결과·로컬 감사 JSON은 업로드하지 않는다.

## S 계산·초급 O/X 실행

기존 추출 결과와 팀원이 생성한 곡별 회귀 예측 CSV가 필요하다. 아래 경로는 로컬 입력 배치 예시다. 고정 참조표는 팀 내부 공유본을 원본 바이트 그대로 공급한다.

```bash
python3 03_classification/difficulty_rules/classify_difficulty.py \
  --features 03_classification/difficulty_rules/local_only/features_run01.csv \
  --predictions results/modeling_rf_xgb_fixed050_v1/all_predictions_oof.csv \
  --reference 03_classification/difficulty_rules/specification/local_only/reference_801.csv \
  --output 03_classification/difficulty_rules/local_only/labels_run01.csv \
  --audit 03_classification/difficulty_rules/local_only/label_audit_run01.json
```

예측 CSV의 모든 행·순서·기존 셀 값을 보존하고 `track_id`로 특성을 연결한다. 1차 조건은 `pred_RandomForest > 0.50 AND pred_XGBoost > 0.50`이다. 참조 801곡과 기존 경계를 재산정하지 않는다. 보류·미선별의 점수와 라벨은 빈칸이며 초급X로 채우지 않는다. 보류가 있으면 결과를 저장하고 종료 코드 2를 반환하므로, 성공 여부와 함께 CSV의 `decision_status` 및 감사 JSON을 확인한다. 입력 계약 오류도 종료 코드 2이지만 출력은 생성하지 않는다.

## 테스트

```powershell
python -m unittest discover -s 03_classification/difficulty_rules/tests -v
```

이 테스트는 합성 PCM 및 파일 처리 검증이다. 실제 음악 난이도 예측 성능을 측정하지 않는다.
