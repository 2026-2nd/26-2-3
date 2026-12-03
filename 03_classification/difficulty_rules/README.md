# 기존 S 기준과 전체 음원 3특성 추출

초급/초급X 수치 기준을 팀원 코드에 연결하기 위한 명세와, 필요한 세 음향 특성의 추출기를 제공한다.

| 내용 | 문서·코드 |
|---|---|
| 초급/초급X 기준 | [CRITERIA.md](specification/CRITERIA.md), [rule_config.json](specification/rule_config.json) |
| 세 특성을 선택한 근거, PDF·기존 모델 결과와의 연결 | [FEATURE_SELECTION_RATIONALE.md](docs/FEATURE_SELECTION_RATIONALE.md) |
| 기존 15특성과 차이, 추출 정의·사용법 | [FEATURE_EXTRACTION.md](docs/FEATURE_EXTRACTION.md) |
| 실행 진입점 | [extract_features.py](extract_features.py) |
| 추출 함수 | [feature_extraction.py](feature_extraction.py) |
| 검증 범위와 결과 | [VALIDATION.md](docs/VALIDATION.md) |
| 원본 근거 | [SOURCE_PROVENANCE.json](docs/SOURCE_PROVENANCE.json) |

## 핵심 계약

- `tempo_bpm`은 기존 15특성에 포함되지만, 현재 30초 특성을 과거 전체 음원 S에 자동 대체하지 않는다.
- `pulse_clarity`, `onbeat_support_deficit`는 기존 15특성에 없는 별도 지표다. `beat_clarity`는 `pulse_clarity`의 별명이 아니다.
- 추출은 전체 파일·22,050Hz·모노·기존 알고리즘으로 수행한다. **97개 미만 검출 박은 기존 규칙대로 보류**하므로 일반적인 30초 클립에 일괄 라벨을 보장하지 않는다.
- S 계산은 고정 참조 801곡과 기존 초급 경계 **40.31072270772645**를 사용한다. 초과하면 초급X다.
- 이번 모듈은 추출과 기준 명세만 제공한다. RF·XGBoost·CNN 학습/추론과 실제 곡 라벨링은 별도 작업이다.

## 실행

Python 3.12와 PATH상의 FFmpeg가 필요하다. 별도 가상환경에서 아래 의존성을 설치한다.

```powershell
python -m pip install -r 03_classification/difficulty_rules/requirements-extraction.txt
python 03_classification/difficulty_rules/extract_features.py --manifest 03_classification/difficulty_rules/local_only/audio_manifest.csv --output 03_classification/difficulty_rules/local_only/features_run01.csv --audit 03_classification/difficulty_rules/local_only/audit_run01.json
```

manifest는 `track_id,audio_path` 두 열이며 상대 음원 경로는 manifest 위치를 기준으로 한다. [가상 경로 예시](examples/audio_manifest.example.csv)를 참고해 실제 로컬 경로로 작성한다. 출력 파일이 이미 있으면 중단한다.

규칙의 고정 기준표는 팀 내부 공유본의 `reference_801.csv`이며 공개 Git에는 포함하지 않는다. 사용할 때 `specification/local_only/`에 두거나 자신의 코드에서 경로를 지정한다. 모델 파일·원음·곡별 결과·로컬 감사 JSON은 업로드하지 않는다.

## 테스트

```powershell
python -m unittest discover -s 03_classification/difficulty_rules/tests -v
```

이 테스트는 합성 PCM 및 파일 처리 검증이다. 실제 음악 난이도 예측 성능을 측정하지 않는다.
