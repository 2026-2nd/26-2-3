# 설치 및 실행 안내

기준일: 2026-12-04. PR #19 병합 및 Issue #9 종료 이후의 Research V2 현황. 기준 커밋: `019e01e7b7ff8f8a5d107c6a28e218cd11a27f24`.

## 1. 목적별 진입점

| 목적 | 권장 경로 | 필요한 내부 입력 |
| --- | --- | --- |
| 결과 확인 | [실험 등록부](EXPERIMENT_LOG.md) 및 연결된 집계 | 없음 |
| 최종 System A 추론 | [integration/predict_clip30.py](../integration/predict_clip30.py) | 동결 RF·XGB, Train 참조 782곡, 음원 |
| EDA·회귀 재실행 | [EDA](../01_eda/README.md) · [회귀](../02_modeling/regression/README.md) | 고정 EDA ZIP·데이터·분할·메타데이터 |
| CNN 학습 및 추론 | [CNN](../02_modeling/cnn/README.md) | 내부 음원·라벨·스펙트럼·checkpoint |
| 동일 PCM 비교 재집계 | [비교](../04_validation/system_comparison/README.md) | 원본 예측 ZIP/CSV·대응표·원음 ZIP |
| REMIX | [REMIX](../05_remix/README.md) | 동결 System A, 후보 및 음원 |

최종 A는 `system_a_rf_xgb_s_clip30_v1`이며, 이전 전곡용 predict.py와 혼용하지 않는다. 공개 저장소만으로 전체 학습·추론의 재현을 보장하지 않는다.

## 2. 최종 System A 실행 (Windows + VSCode)

Python 3.12 계열, Git, PATH에 FFmpeg를 준비한다. Anaconda는 사용하지 않아도 된다. 코드/계약 해시 검사 때문에 자동 CRLF 변환을 피한다. 이미 복제했다면 기존 작업 파일 위에 새로 복제하지 않는다.

현재 V2 통합 브랜치의 준비 예시:

~~~powershell
git clone -c core.autocrlf=false -b research-v2 https://github.com/2026-2nd/26-2-3.git
cd 26-2-3
git rev-parse HEAD
py -3.12 -m venv local_inputs/.venv-system-a-clip30
.\local_inputs\.venv-system-a-clip30\Scripts\python.exe -m pip install -r integration/requirements-clip30.txt
ffmpeg -version
~~~

최종 main 병합 후에는 실제 제출 커밋을 기준으로 실행한다. `local_inputs/`에 검증된 팀 내부 원본 ZIP을 공급한다.

| 파일 | 역할 |
| --- | --- |
| Repo_02_modeling_regression.zip | 동결 RF·XGB (`rf_xgb_fixed050_v1`) |
| team3_clip30_reference_teamshare_20261203.zip | 동결 782곡 참조와 보정 |

~~~powershell
.\local_inputs\.venv-system-a-clip30\Scripts\python.exe integration/prepare_clip30_inputs.py --model-zip local_inputs/Repo_02_modeling_regression.zip --clip30-zip local_inputs/team3_clip30_reference_teamshare_20261203.zip
~~~

해시 검증을 통과하면 두 .joblib 파일은 `models/rf_xgb_fixed050_v1/`, 참조 CSV는 `03_classification/difficulty_rules/clip30/local_only/reference_30s.csv`에 배치된다. 비동일 기존 파일은 덮어쓰지 않는다.

실제 전곡 MP3를 `local_inputs/song.mp3`로 준비한 예:

~~~powershell
.\local_inputs\.venv-system-a-clip30\Scripts\python.exe integration/predict_clip30.py --audio local_inputs/song.mp3 --track-id demo01 --audio-scope full --output-dir integration/local_only/final_demo01
~~~

기존 클립 목록은 UTF-8 CSV `integration/local_only/audio_manifest.csv`로 준비한다. 아래는 형식 예시이며 실제 파일 경로로 바꾼다. 상대경로는 manifest 기준이다.

~~~csv
track_id,audio_path
demo01,audio/demo01.wav
demo02,audio/demo02.wav
~~~

~~~powershell
.\local_inputs\.venv-system-a-clip30\Scripts\python.exe integration/predict_clip30.py --manifest integration/local_only/audio_manifest.csv --audio-scope clip --output-dir integration/local_only/final_demo02
~~~

전곡 목록은 full, 기존 25~30초 클립은 clip으로 명시한다. 같은 실행에서 두 범위를 섞지 않으며 31초 초과 원본은 clip으로 거부한다. 매 실행마다 새 출력 폴더를 사용한다.

- `predictions.csv`: RF·XGB 예측, 판정 상태, S와 O/X, 해시 및 품질.
- `summary.json`: 판정·선별 집계.
- `audit.local.json`: 실제 환경·원본 경로·해시 등 내부 감사 기록.
- 미선별·보류는 X가 아니다. 보류 시 결과 저장 후 종료 코드 2가 반환될 수 있으므로 사전 입력 계약 실패와 구분한다.

기존 Windows 11 실제 A 30곡 실행은 Python 3.12.10, FFmpeg 9.1, scikit-learn 1.8.0, xgboost-cpu 3.1.3, librosa 0.11.0이었다([실행 집계](../04_validation/system_a/summary.json)). 현재 안내는 원래 실행 계약을 정리한 것으로 새 PC에서 전부 실행했다는 뜻이 아니다. 이전 통합 환경과 새 환경의 numba/llvmlite 버전 차이 때문에 venv를 분리한다. xgboost 배포판을 추가로 중복 설치하지 않는다. [호환성](../integration/MODEL_PACKAGE_COMPATIBILITY.md)을 참조한다.

~~~powershell
.\local_inputs\.venv-system-a-clip30\Scripts\python.exe -m unittest discover -s integration/tests -v
~~~

상세 계약·테스트·해시 검증은 [공식 통합 안내](../integration/README_clip30.md)를 우선한다. FFmpeg 버전이나 디코딩 방식에 따른 PCM 차이는 해시 검사를 무시하여 해결하지 않는다.

## 3. 기존 비교 결과 재집계

공개 [EDA 집계](../01_eda/results/), [회귀 집계](../02_modeling/regression/results/), [30초 규칙 검증](../03_classification/difficulty_rules/clip30/docs/validation_summary.json), [동일 PCM 비교](../04_validation/system_comparison/summary.json), [REMIX 집계](../05_remix/results/summary.json)는 원본 없이 읽을 수 있다.

동일 PCM 30곡 재집계는 Python 표준 라이브러리로 실행한다. 다음 5개 원래 내부 입력을 `04_validation/local_only/`에 공급한다. 실제 경로·해시는 [비교 실행 문서](../04_validation/system_comparison/README.md)에 따른다.

~~~powershell
python 04_validation/system_comparison/aggregate_paired30.py --system-a-zip "04_validation/local_only/System_A_30곡_평가결과(1).zip" --cnn-csv "04_validation/local_only/cnn_external30_predictions_SHARE.csv" --mapping-csv "04_validation/local_only/private_mapping.csv" --beginner-zip "04_validation/local_only/초급_linedance.zip" --advanced-zip "04_validation/local_only/라인댄스_고급_15곡원본.zip" --output-dir "04_validation/local_only/paired30_reaggregate"
~~~

이는 기존 예측의 입력·해시 검증 및 지표 재집계이며 새 추론·재학습이 아니다. 61곡의 A/B PCM 불일치와 11곡의 장르 미확정은 별도 한계이다.

## 4. 단계별 재실행 및 검증 범위

각 모듈의 원래 requirements와 입력 계약을 따르며 재학습·그래프 재생성은 원래 결과를 덮어쓰지 않는 분리된 복사본에서 진행한다.

| 단계 | 실행 안내 |
| --- | --- |
| V2 EDA | [EDA README](../01_eda/README.md)의 prepare_inputs.py 및 EDA.ipynb; 원본 EDA_Analysis.zip |
| V2 회귀 | [회귀 README](../02_modeling/regression/README.md)의 train_rf_xgb_fixed050.py 및 plot_rf_xgb_fixed050.py; 고정 공통 데이터 |
| 30초 S | [clip30 README](../03_classification/difficulty_rules/clip30/README.md)의 extract.py, classify.py; 일반 추론에서 참조 재교정 금지 |
| CNN | [CNN README](../02_modeling/cnn/README.md)의 extract_spectrograms.py, train.py, predict.py; 별도 환경과 내부 데이터/가중치 |
| GRU·MLP 및 B 61곡 | [학습](../04_validation/system_b_clip30/MODEL_TRAINING_RECORD.md), [환경](../04_validation/system_b_clip30/ENVIRONMENT.md), [코드](../04_validation/system_b_clip30/repro/); 원래 입력, 모델·장르 대응 필요 |
| A 61곡 | [집계 안내](../04_validation/system_a_clip30/README.md)의 evaluate_system_a.py; 원래 예측 및 장르표 필요 |
| REMIX | [REMIX README](../05_remix/README.md)의 remix_experiment.py, plot_remix.py, confirm_system_a_clip30.py; 동결 A 및 내부 후보/음원 필요 |

2,270곡 전수 2차 판정은 범위에서 제외되었다. 청중 5곡 및 실제 인간 난이도 타당성 검증은 아직 완료되지 않았다. 원본·모델·곡별 자료는 공개 Git에 올리지 않는다.

## 5. 이전 연구 실행 절차 (보존)

아래는 이전 원문 안내이다. 현재 System A 실행에는 앞의 2절을 적용한다.

## Windows + VSCode

기존 FMA 실험은 Python 3.12.14 환경에서 수행되었다. Windows 안내는 실행 준비 절차이며 전체 재현을 보장하지 않는다. Anaconda는 필요하지 않다.

```powershell
git clone https://github.com/2026-2nd/26-2-3.git
cd 26-2-3
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python --version
ffmpeg -version
ffprobe -version
curl.exe --version
```

FFmpeg/ffprobe 및 curl은 원본 음원부터 처리하는 경로에 필요하다. 패키지 설치가 실패하면 임의로 버전을 바꾸기 전에 환경과 오류를 기록한다. 루트 requirements.txt는 원본 FMA 통합 실험의 기존 버전을 보존한다.

## 현재 가능한 범위

코드 및 방법론 확인이 가능하다. 공개되지 않은 데이터는 기존 팀 내부 원본에서 적법하게 확보하고 docs/EDA.md 및 docs/UPLOAD_SCOPE.md의 위치에 배치한다. 필요한 파일이 없으면 전체 검증 명령을 실행 완료로 기록하지 않는다.

입력이 준비된 복사본에서 기존 EDA 검증 절차:

```powershell
python data/original/data/pipeline/validate_dataset.py data/original/data
python src/audit_audio_features.py --require-complete
```

감사 스크립트가 일부 결과를 다시 쓰므로 원본 보존을 위해 별도 복사본에서 실행한다.

## 후속 작업

FMA 회귀 결과 확인과 원본 입력을 사용하는 재실행 방법은 [FMA_MODELING.md](FMA_MODELING.md)를 참조한다. 외부 참조·추천 실행은 아래 안내를 따르며 Sprint 실험 명령은 후속 반영한다. 특히 Sprint는 experiments/linedance/를 독립 실행 루트로 유지한다. 원본/변형 음원, 대용량 모델 및 제한된 입력은 팀 내 허용된 위치에서 공급한다.

GitHub 인증은 개인 환경에서 관리하며 토큰을 코드·노트북·커밋에 포함하지 않는다.

## 외부 참조 및 추천 분석

[참조 연구 및 재검증 안내](LINEDANCE_REFERENCE.md)의 원본 입력 경로 및 명령을 사용한다. 공개 집계표만 확인하려면 notebooks/03_linedance_reference/summary.ipynb를 실행한다. 원본 다운로드 없이 결과를 읽으며, 재분석 시에는 원본과 분리한 복사본을 사용한다.

VSCode에서 공개 요약 노트북을 실행할 경우 별도의 Jupyter Python 커널이 필요하다. 예: `python -m pip install ipykernel` 후 VSCode Jupyter 확장에서 프로젝트의 .venv를 커널로 선택한다. 이 추가 안내는 기존 FMA 학습 requirements와 실험 설정을 변경하지 않는다.

[공개 범위](UPLOAD_SCOPE.md) · [공통 계약](CONTRACTS.md) · [최신 상태](PROJECT_STATUS.md)
