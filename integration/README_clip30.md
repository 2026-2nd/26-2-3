# System A — 30초 동기화 통합 버전

2026-12-03 · Issue #9 후속 통합. 기준 커밋 `931c1d77d0b312500cba163a12428a96c9aa4005` (PR #8, #10 병합 이후).

## 처리 방식

```mermaid
flowchart TD
    A[입력: 전체 음원 또는 기존 클립] --> B[mono 22050 Hz / 25~30초 PCM]
    B --> C[기존 15특성 + 결측 지표 2개]
    C --> D[동결 RF와 XGBoost]
    D --> E{두 예측 모두 0.50 초과?}
    E -- 아니오 --> F[not_selected]
    E -- 예 --> G[동일 PCM의 30초용 3특성]
    G --> H{PCM 해시와 구간 일치 / 품질 조건 충족?}
    H -- 아니오 --> I[hold]
    H -- 예 --> J[Train 782곡 ECDF / S]
    J --> K{S ≤ 39.89769820971866?}
    K -- 예 --> L[초급 O]
    K -- 아니오 --> M[초급 X]
```

1차는 기존 `predict.py`의 함수와 `system_a_contract.json`의 회귀 모델·17개 입력 열·결측 처리를 그대로 사용한다. 2차는 PR #10의 `clip30/features.py`, `clip30/scoring.py`를 직접 호출한다. 별도 구현으로 S를 다시 계산하지 않는다. 세 특성, ECDF 계산, 각 1/3 가중치, 17박 품질 조건, 참조 782곡, 경계값은 PR #10과 동일하다. 두 단계의 PCM SHA-256, 시작 시각, 길이가 모두 일치해야 라벨을 출력한다. 미선별·보류는 초급 X와 구분한다. 기존 전체 음원용 시스템은 [기존 README](README.md)와 `predict.py`로 그대로 실행할 수 있다. 새 버전 ID는 `system_a_rf_xgb_s_clip30_v1`, 라벨 버전은 `beginner_binary_clip30_v1`이다.

`--audio-scope full`은 디코딩된 원곡 길이 D의 `max(0, floor(D/2)-15)`초부터 최대 30초, `--audio-scope clip`은 기존 클립의 시작부터 최대 30초를 사용한다. clip 원본 길이 31초 초과는 거부한다. 25초 미만은 보류한다. PCM 절단은 FMA 기존 압축 스트림 복사와 비트 단위로 동일하다는 뜻이 아니다.

## 실행 (Windows + VSCode, PowerShell)

Python 3.12, FFmpeg PATH 설정 및 Git의 LF 유지가 필요하다. 기존 환경과 새 환경의 numba/llvmlite 고정 버전이 다르므로 별도 venv를 사용한다. PR #11 당시에는 해당 Windows 환경을 실측하지 않았다. 이후 PR #15에서 Windows 11 30곡 실제 평가를 수행했다([집계](../04_validation/system_a/summary.json)). 검증 환경 및 버전 차이는 아래 결과 JSON에 기록했다.

```powershell
py -3.12 -m venv local_inputs/.venv-system-a-clip30
.\local_inputs\.venv-system-a-clip30\Scripts\Activate.ps1
python -m pip install -r integration/requirements-clip30.txt
ffmpeg -version
python integration/prepare_clip30_inputs.py --model-zip "C:\path\Repo_02_modeling_regression.zip" --clip30-zip "C:\path\team3_clip30_reference_teamshare_20261203.zip"
python integration/predict_clip30.py --audio "C:\path\song.mp3" --track-id sample_01 --audio-scope full --output-dir integration/local_only/clip30_run01
python integration/predict_clip30.py --manifest integration/local_only/audio_manifest.csv --audio-scope clip --output-dir integration/local_only/clip30_run02
```

입력 ZIP의 두 모델 및 782곡 참조표만 검증하여 복사한다. 공유 ZIP에 있는 calibration JSON과 저장소의 동결 JSON은 바이트가 동일해야 한다. 기존 비동일 파일을 덮어쓰지 않는다. 모델 바이너리·참조표·원음·곡별 출력·감사 로그는 로컬 전용이다. ZIP 및 901곡 저장 특성표를 GitHub에 넣지 않는다.

manifest는 `track_id,audio_path` 두 열만 허용하고 행 순서를 보존한다. 한 실행에서 동일 audio-scope를 사용한다. 출력 폴더는 기존 폴더와 달라야 한다. `predictions.csv`에 공통 비교 열(`system_id`, `track_id`, `binary_beginner`, `decision_status`, `decision_reason`) 및 S 버전, PCM 해시, 품질 상태를 저장한다. `summary.json`은 전체·선별 집합의 판정 수를 구분한다. `audit.local.json`은 입력 경로와 오류 및 환경/코드/모델/참조 해시를 기록하므로 공개하지 않는다. 보류가 있으면 결과를 저장하고 종료 코드 2를 반환한다. CLI 사전 계약 실패는 별개이다.

## 실제 검증 결과

상세 집계는 [verification_clip30.json](verification_clip30.json)을 참조한다.

- 기존 6개 + 추가 8개 코드/설정의 Git blob 해시 일치, 두 회귀 모델 및 새 참조·설정·보정 해시 일치.
- 기존 9개 및 새 12개 통합 테스트(합성/모의) 통과. 저장 FMA Test 783곡의 회귀 예측 재현; 각 모델 0.50 경계 판정 불일치 0건. 새로운 성능 검증 또는 재학습이 아니다.
- 팀 내부 901곡의 저장 특성으로 S/O/X/보류 재계산: O 308, X 591, 보류 2, 판정 불일치 0건. 기존 특성표의 재현이며 원음 재추출·OOF 결합이 아니다.
- 일반 음악 3곡 실행: 2곡은 X, 1곡은 미선별. 선별 2곡 모두 양 단계의 PCM 해시·구간 일치. 짧은 음원/없는 파일 각 1개는 보류. 동일 PCM의 float WAV 입력으로 clip 모드 재실행했을 때 S·라벨·박 수 일치, RF 수치 차이는 약 1e-16로 허용 오차 1e-12 이내. 세 음원과 평가 대상 30곡의 원본 MP3 SHA-256 중복은 0개(음향 지문 검증은 아님).

재현 명령:

```powershell
python -m unittest discover -s integration/tests -v
python integration/verify_regression.py --eda-zip "C:\path\EDA_Analysis.zip" --model-zip "C:\path\Repo_02_modeling_regression.zip"
```

PR #11 시점 미수행 기록: 최신 OOF 선별 2,270곡의 전수 적용, FMA 다운로드, CNN 비교, 선정용 30곡 평가, 청중 실험, REMIX, 시스템 선정. 901곡 재계산 수치는 초급 음악의 실제 정확도가 아니다. Issue #9의 전체 완료 여부는 후속 검토·실험에 따라 결정한다.

현재는 PR #12·#14~#17·#19의 REMIX와 비교·평가가 반영되었으며 2,270곡 전수 2차 판정은 범위에서 제외했다. 청중 5곡은 미실행이다. [최신 상태](../docs/PROJECT_STATUS.md) · [제출용 안내](../docs/SUBMISSION.md).

## PR #11 리뷰 반영

[설치 버전 검사 호환성 수정 및 검증 기록](MODEL_PACKAGE_COMPATIBILITY.md). 기존 회귀 requirements의 xgboost-cpu를 사용하며, 같은 버전의 xgboost 배포판을 추가로 설치할 필요가 없다.
