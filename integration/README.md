# System A — 기존 RF·XGBoost + S 기준식 통합

2026-12-03. 기존 연구의 학습 및 특성 정의를 변경하지 않고, 단일 전체 음원 또는 음원 목록을 입력받아 초급 적합성을 판정한다. CNN은 아직 연결하지 않으며, 두 시스템의 동일 30곡 비교와 최종 시스템 선정은 후속 단계이다.

> **30초 통합 버전 추가:** [System A — 30초 동기화 통합 버전](README_clip30.md). 아래는 기존 전체 음원용 버전의 재현 기록이다.

## 처리 흐름

```mermaid
flowchart TD
    A[전체 음원: mono 22050 Hz] --> B[중앙 최대 30초 PCM]
    B --> C[기존 15특성 + 결측 지표 2개]
    C --> D[동결 RF와 XGBoost 예측]
    D --> E{둘 다 0.50 초과?}
    E -- 아니오 --> F[not_selected]
    E -- 예 --> G[전체 PCM의 기존 3특성]
    G --> H{품질 조건 충족?}
    H -- 아니오 --> I[hold]
    H -- 예 --> J[기존 참조 801곡 ECDF와 고정 S]
    J --> K{S ≤ 40.31072270772645?}
    K -- 예 --> L[초급 O]
    K -- 아니오 --> M[초급 X]
```

- 1차는 `rf_xgb_fixed050_v1`에서 저장한 두 모델을 사용한다. 원래 15특성, `tempo_missing`, `regularity_missing`의 순서 및 RF의 기존 imputer를 유지한다. XGBoost의 native missing 처리도 유지한다. 예측값을 반올림하거나 클리핑하지 않는다.
- 2차는 `03_classification/difficulty_rules/`의 전체 음원 추출기와 `difficulty_scoring.py`를 호출한다. S 계산·ECDF·가중치·97개 검출 박 등의 품질 조건과 기준값은 변경하지 않는다. 두 모델 모두 0.50을 초과할 때만 실행한다.
- 중앙 구간은 디코딩된 전체 PCM의 길이 D에서 `max(0, floor(D/2)-15)`초부터 최대 30초이다(30초 이하이면 처음부터). FMA의 원래 정수 초 중심 절단 관례를 따르지만, 압축 스트림 복사와 디코딩 후 PCM 절단이 완전히 동일하다고 주장하지 않는다. 기존 클립과 전체 음원의 차이 및 영역 이동을 해석에 반영한다. 25초 미만은 보류한다.
- `system_a_contract.json`에 원본 모델, 참조표, 코드 버전/해시를 고정했다. 새로운 모델이나 기준을 적용하려면 별도의 버전과 합의가 필요하다.

## 환경 및 로컬 입력

Windows + VSCode 기준으로 Python 3.12 계열 및 PATH에 FFmpeg를 설치하고, 기존 모델링/추출기의 고정 requirements를 함께 사용한다. CNN은 별도 환경을 사용한다. 이번 검증 환경은 Linux Python 3.13.5이며, Windows/Python 3.12 환경을 직접 실행한 것은 아니다. 실제 검증 버전은 `verification_summary.json` 참조.

Git checkout에서 원본 코드/설정의 바이트 해시를 확인하므로 자동 CRLF 변환을 하지 않도록 한다. 예를 들어 새 복제 시 `git clone -c core.autocrlf=false -b research-v2 https://github.com/2026-2nd/26-2-3.git` (통합 PR 병합 전에는 통합 브랜치를 지정). 이미 내려받은 코드의 줄바꿈을 임의로 바꾸지 않는다.

저장소 루트에서 PowerShell 실행:

```powershell
py -3.12 -m venv local_inputs/.venv-system-a
.\local_inputs\.venv-system-a\Scripts\Activate.ps1
python -m pip install -r integration/requirements.txt
ffmpeg -version
python integration/prepare_local_inputs.py --model-zip "C:\path\Repo_02_modeling_regression.zip" --rules-zip "C:\path\team3_difficulty_rules_with_extractor_share_20261203.zip"
```

`prepare_local_inputs.py`는 원본 ZIP에서 모델 2개와 801곡 참조표만 해시 검증 후 복사한다. 기존 비동일 파일을 덮어쓰지 않는다. 다운로드 받은 임의의 joblib 대신 반드시 검증된 팀 내부 파일을 사용한다. 모델/참조표와 원음은 공개 저장소에 올리지 않는다.

## 단일 음원 / 목록 실행

```powershell
python integration/predict.py --audio "C:\path\song.mp3" --track-id sample_01 --output-dir integration/local_only/run01
python integration/predict.py --manifest integration/local_only/audio_manifest.csv --output-dir integration/local_only/run02
```

manifest는 UTF-8 CSV이며 `track_id,audio_path` 두 열만 사용한다. 상대경로는 manifest가 있는 폴더 기준이다. 실제 평가용 정답 라벨은 입력하지 않는다. 중복 ID와 추가 열은 거부한다. 출력 폴더는 기존 폴더가 아닌 새 로컬 경로를 지정한다. 출력 CSV의 행 순서는 manifest와 동일하다.

```csv
track_id,audio_path
sample_01,audio/sample_01.mp3
sample_02,audio/sample_02.mp3
```

| 결과 | 내용 |
| --- | --- |
| `predictions.csv` | 1차 17특성·두 예측값·선별 결과, 전체 음원 3특성·S·라벨 및 품질 상태 |
| `summary.json` | 판정 상태 및 O/X 개수, 판정 가능률 |
| `audit.local.json` | 실제 환경·입력 경로·모델/참조/코드 해시·오류/경고; 팀 내부만 보관 |

공통 비교 출력으로 `system_id`, `track_id`, `binary_beginner`(O/X/빈값), `decision_status`(`labeled`, `not_selected`, `hold`), `decision_reason`을 유지한다. `not_selected`와 `hold`는 X로 치환하지 않는다. 2차 미실행 시 S 및 라벨이 비어 있는 것은 정상이다. 보류가 한 곡이라도 있으면 출력 저장 후 종료 코드 2를 반환한다. 사전 계약/입력 오류는 출력 생성 없이 중단한다. 출력 파일을 Git에 추가하지 않는다.

## 검증

```powershell
python -m unittest discover -s integration/tests -v
python integration/verify_regression.py --eda-zip "C:\path\EDA_Analysis.zip" --model-zip "C:\path\Repo_02_modeling_regression.zip"
```

- 공개 테스트 9개: 합성/모의 데이터의 통합 제어 흐름 및 경계값 검증이다.
- 실제 저장 모델 2개로 기존 FMA Test 783곡의 예측값을 재현했다. 이는 이전 Test 예측에 대한 이관 검증이며 새로운 성능 평가/튜닝이 아니다.
- 별도 일반 음악 3곡과 오류 입력 2개로 CLI를 두 차례 실행했다. 실제 음악 3곡의 결과 행은 일치했다. 평가 대상 30곡과 시험용 3곡의 원본 MP3 파일 SHA-256 교집합은 0개이다(다른 편집본까지 확인한 것은 아님). 이 결과는 기능 검증이지 정확도 평가가 아니다.
- 전체 30곡은 시스템 선정용 공통 비교 평가에 보존한다. 이후 두 시스템의 모델/규칙을 먼저 고정하고 동일 음원·ID·라벨로 비교한다. 미선별·보류 및 판정 가능률을 별도 보고하며, 최종 시스템 선택에 사용한 30곡을 독립 최종 테스트셋이라고 부르지 않는다. CNN의 입력/출력과 비교 지표는 결과 확보 후 팀이 결정한다.

현재 완료 범위: System A 실행 코드, 로컬 입력 준비, 모델 이관·통합 동작 검증. 30곡 평가·CNN 비교·일반 음악 5곡 청중 실험·REMIX·최종 시스템 선정은 수행하지 않았다.
