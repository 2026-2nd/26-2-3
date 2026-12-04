# 제출용 실행·검증 안내

기준: 최종 연구 통합 PR [#21](https://github.com/2026-2nd/26-2-3/pull/21), 커밋 `b596e51dd5b05180ddd35dc9af9d3bbb3b901301`. 이 단계는 기존 코드·모델·수치·그림을 변경하지 않고 평가 접근성과 재현성 검증을 추가한다. 실제 성공 여부는 [Actions 실행 기록](https://github.com/2026-2nd/26-2-3/actions/workflows/submission-verification.yml)을 확인한다.

## 1. 검증 수준과 시작 방법

| 수준 | 무엇을 확인하는가 | 추가 자료 |
| --- | --- | --- |
| 공개 자동 검증 | 동결 Git blob, 집계 산술, 공개 계약 해시, 분할 감사 기록, 링크·제한 경로 | 없음 |
| 모듈 테스트 | 기존 로직과 합성·모의 입력 단위 테스트 | 모듈별 고정 환경, FFmpeg |
| 공개 노트북 | 공개 집계 직접 읽기, 기존 그림 표시, 지표 재계산 | 노트북 실행 환경 |
| 저장 결과 재현 | 원래 783곡 회귀 예측 및 30곡 기존 예측 재집계 | 허가된 원래 입력과 모델 |
| 실제 추론·재학습 | 음원에서 동결 모델 실행, 별도 작업 트리의 명시적 재학습 | 원음·원본 ZIP·동결 가중치·참조표 |

공개 검증은 학습이나 실제 원음 추론이 아니다. 분할 중복 0은 원래 감사표와 일치하는지 확인하며 원래 곡별 자료가 없으면 새로 검사한 것으로 해석하지 않는다. 모델 파일의 해시 확인과 모델 역직렬화·예측도 구분한다.

~~~powershell
git clone -c core.autocrlf=false https://github.com/2026-2nd/26-2-3.git
cd 26-2-3
python --version
python run_all.py --list
python run_all.py verify --json-output local_inputs/submission_checks/public_audit.json
~~~

Python 3.12와 Git이 필요하다. ZIP 다운로드가 아닌 Git 복제를 권장한다. 원래 파일의 바이트 해시를 확인하므로 CRLF 자동 변환을 피한다. 출력은 기존 파일을 덮어쓰지 않으므로 재실행 시 새 파일명을 지정한다.

## 2. 공개 검토 노트북

[FINAL_REVIEW.ipynb](../notebooks/FINAL_REVIEW.ipynb)은 공개 CSV/JSON 및 검증된 기존 그림만 읽는다. 모델을 새로 학습하거나 외부 음원을 호출하지 않는다.

~~~powershell
py -3.12 -m venv local_inputs/.venv-review
.\local_inputs\.venv-review\Scripts\python.exe -m pip install -r requirements-review.txt
.\local_inputs\.venv-review\Scripts\python.exe run_all.py review
~~~

실행된 노트북은 `local_inputs/submission_checks/evaluator.executed.ipynb`에 보관한다. 원본 노트북은 변경하지 않는다. 다른 파일명을 사용하려면 `review --output local_inputs/submission_checks/review2.ipynb`를 사용한다.

## 3. 고정 환경별 모듈 테스트

코어 환경:

~~~powershell
py -3.12 -m venv local_inputs/.venv-core
.\local_inputs\.venv-core\Scripts\Activate.ps1
python -m pip install -r integration/requirements-clip30.txt
ffmpeg -version
python run_all.py core-tests
~~~

CNN은 별도 환경이다.

~~~powershell
py -3.12 -m venv local_inputs/.venv-cnn
.\local_inputs\.venv-cnn\Scripts\Activate.ps1
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r 02_modeling/cnn/requirements.txt
python run_all.py cnn-tests
~~~

FFmpeg/ffprobe는 PATH에 설치한다. 원래 버전 계약을 임의로 변경하지 않는다. 모듈 테스트는 실제 곡의 성능 재평가가 아니다.

## 4. 승인된 내부 입력과 재현 명령

| 입력 | 사용처 |
| --- | --- |
| EDA_Analysis.zip | EDA·회귀 데이터 15특성, 고정 split/metadata |
| Repo_02_modeling_regression.zip | 동결 RF·XGB 및 저장 Test 예측 |
| team3_clip30_reference_teamshare_20261203.zip | 동결 782곡 참조표와 계약 |
| System_A_30곡_평가결과(1).zip, cnn_external30_predictions_SHARE.csv, private_mapping.csv 및 원래 초급/고급 원음 ZIP | 동일 PCM 30곡의 원래 예측 재집계 |
| CNN·GRU·MLP 가중치 및 해당 입력, REMIX 후보와 원음 | 각 단계의 실제 모델·응용 실험 재현 |

원래 팀 자료를 허가된 위치에서 확보한 경우에만 사용한다. GitHub에 입력·모델·곡별 예측·개인정보·인증정보를 강제로 추가하지 않는다. 단계별 원본 이름과 위치는 [설치 안내](SETUP_GUIDE.md)를 우선한다.

~~~powershell
python run_all.py prepare-eda --eda-zip local_inputs/EDA_Analysis.zip
python run_all.py prepare-models --model-zip local_inputs/Repo_02_modeling_regression.zip --clip30-zip local_inputs/team3_clip30_reference_teamshare_20261203.zip
python run_all.py inputs
python run_all.py replay-regression --eda-zip local_inputs/EDA_Analysis.zip --model-zip local_inputs/Repo_02_modeling_regression.zip
python run_all.py predict --audio local_inputs/song.mp3 --audio-scope full --output-dir local_inputs/demo01
~~~

동일 PCM 30곡 기존 예측 재집계:

~~~powershell
python run_all.py compare30 --system-a-zip "local_inputs/System_A_30곡_평가결과(1).zip" --cnn-csv local_inputs/cnn_external30_predictions_SHARE.csv --mapping-csv local_inputs/private_mapping.csv --beginner-zip local_inputs/초급_linedance.zip --advanced-zip local_inputs/라인댄스_고급_15곡원본.zip --output-dir local_inputs/paired30_review
~~~

재학습은 원래 결과를 덮어쓰지 않도록 별도 worktree에서만 명시적으로 실행한다.

~~~powershell
python run_all.py retrain-regression --eda-zip local_inputs/EDA_Analysis.zip --workdir ../team3-regression-recheck --jobs 2
~~~

이 새 실행의 결과는 고정된 제출 결과와 비교해야 한다. 같은 해시의 결과가 나온다고 미리 보장하지 않는다. 새 환경에서 실제 재학습한 기록이 없으면 완료로 처리하지 않는다. EDA 전체·CNN·GRU·MLP·REMIX의 상세 실행은 [설치 안내](SETUP_GUIDE.md)의 단계별 원래 스크립트와 계약을 사용한다.

## 5. 평가 근거 연결

| 검증 대상 | 원래 근거 |
| --- | --- |
| 연구 설계 및 EDA | [EDA 보고](../01_eda/EDA_report.md), [분할 감사](../01_eda/results/split_overlap.csv) |
| 회귀 기준선·성능 | [Test 지표](../02_modeling/regression/results/test_metrics.csv), [실행 기록](../02_modeling/regression/results/run_audit.json) |
| OOF·경계 | [교차표](../02_modeling/regression/results/oof_top_both_vs_true_top.csv), [경계 민감도](../02_modeling/regression/results/threshold_sensitivity.csv) |
| 30초 S | [검증 집계](../03_classification/difficulty_rules/clip30/docs/validation_summary.json), [보정](../03_classification/difficulty_rules/clip30/calibration_30s.json), [System A 계약](../integration/system_a_clip30_contract.json) |
| CNN 및 동일 PCM 비교 | [CNN 설명](../02_modeling/cnn/README.md), [30곡 비교 집계](../04_validation/system_comparison/summary.json) |
| 일반 61곡 | [A 집계](../04_validation/system_a_clip30/results/general61_summary.json), [B 집계](../04_validation/system_b_clip30/results/general61_genre_summary.json) |
| REMIX | [120조건](../05_remix/results/variant_results.csv), [변형 집계](../05_remix/results/summary.json) |
| 연구 이력·Git 협업 | [결정 사항](DECISIONS.md), [실험 등록부](EXPERIMENT_LOG.md), [상태](PROJECT_STATUS.md) |

[동결 목록](submission/frozen_manifest.json)은 #21 병합 기준의 기존 추적 파일 중 편집 대상으로 지정한 문서와 ignore 설정을 제외한 334개를 Git blob SHA-1으로 기록한다. 이는 Git 객체 동일성을 확인하는 목록이다. SHA-256 계약과 혼동하지 않는다. [검증 코드](../tools/verify_submission.py)는 실제 파일을 읽어 검사하고 하나라도 실패하면 비정상 종료한다. 파일명·ignore 점검은 전체 내용·라이선스·Git 전체 이력에 대한 법적 감사가 아니다.

### 사전 검증 기록 (2026-12-04)

[사전 검증 JSON](submission/preflight_audit.json)은 통합 이후 실제 수행한 원격 파일·상대경로 대조, 공개 집계의 독립 재계산 및 원래 회귀 입력 3개에 대한 Python 검증을 기록한다. 첨부 원본 FMA_LineDance_Project.zip의 데이터·split·metadata SHA-256이 최종 회귀 run_audit와 모두 일치했고, 실제 5,258행에서 아티스트 분할 간 중복이 0건이었다. 입력은 공개 Git에 추가하지 않았다. 이는 GitHub Actions 또는 전체 Python 검증기·노트북·모델 재학습을 실행한 증명이 아니다. 해당 실행 여부는 Actions 기록으로 별도 확인한다.

### 별도 회귀 재학습 검증 기록 (2026-12-04)

최종 제출 기준 커밋 `45e1bd6056ce55f122bb7cef1d3c85a60aaa77ca`의 원래 회귀 학습 코드를 그대로 재실행하였다. 승인된 원래 입력 3개 SHA-256 일치, 정상 종료(164.2초), 공개 집계 16개 Git blob 일치, 공개 지표표 40개 항목 일치(38개 수치 및 2개 공란), OOF 2,270곡 일치를 기록한다. 실행 환경 차이와 곡별 Test 예측 CSV 해시 불일치가 있어 행별·모델 바이너리의 동일성은 주장하지 않는다. 원래 동결 모델과 결과는 변경하지 않았다. [실제 재학습 검증 증빙](submission/regression_retraining/README.md). 공개 자료만으로 전체 재학습이 가능한 것은 아니다.

## 6. 현재 제외·제한된 연구

- 2,270곡 전체 2차 판정은 최종 범위에서 제외하였다.
- 청중 5곡 평가 및 실제 인간 난이도 검증은 미실행이다.
- 30곡은 수집 집단의 대리 라벨이며, V1 열람 이력과 소표본 한계가 있다.
- 일반 61곡에는 정답이 없고 A/B PCM 불일치 및 장르 미확정 11곡이 있다.
- 팀 내부 원음과 모델을 확보하지 못하면 실제 추론·전체 재학습의 재현은 제한된다.
- 외부 수집 음원의 세부 날짜와 승인 증빙은 별도 확인이 필요하다.
- 오늘 작업은 GitHub 코드 제출 준비에 한정하며 최종 보고서·발표물은 별도 과업이다.
