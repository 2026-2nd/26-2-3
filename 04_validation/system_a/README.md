# System A 외부 30곡 평가 — 동결 모델의 탐색적 비교·선정 결과

실행일 2026-12-03 · 모델 `system_a_rf_xgb_s_clip30_v1` · 라벨 `beginner_binary_clip30_v1`

## 평가 목적과 고정 조건

기존 연구에서 수집한 초급 안무용 음악 15곡 및 고급 안무용 음악 15곡에 대해 System A를 적용한다. 초급 폴더는 O(1), 고급 폴더는 X(0)로 대응시킨다. 이는 음악 자체의 난이도를 사람이 검증한 정답이 아니라 해당 안무 등급에 따라 수집한 집단 라벨이다. 동일 30곡은 과거 연구에도 사용되었으며, 이번에는 두 시스템의 탐색적 비교·선정을 위한 표본으로 사용한다.

- 입력: 두 집단의 원본 MP3에서 전체 디코딩 후 `max(0, floor(D/2)-15)`초부터 30초를 추출한 22,050 Hz 모노 float32 WAV. 고급 집단의 별도 무음 제거 전처리본은 사용하지 않는다.
- 실행 코드: `research-v2`의 `92660a21477718bfbbb7058d59cd2f7044632724` (PR #13 병합 시점). [System A clip30](../../integration/README_clip30.md)의 동결 RF·XGBoost 및 30초 S 규칙을 사용한다.
- 1차 선별: RF 및 XGBoost 예측값 모두 엄격히 0.50 초과.
- 2차 판별: 최소 17박 및 고정 품질 조건, Train 782곡 참조 ECDF, S 경계 `39.89769820971866` 이하 O. 품질 보류·미선별은 X로 치환하지 않는다.
- 30곡의 평가 라벨은 추론에 사용하지 않는다. 모델·참조·임계값의 재학습 및 재조정은 하지 않았다.

## 실제 실행 결과

| 수집 집단 | 판정 O | 판정 X | 1차 미선별 | 보류 | 합계 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 초급(15곡) | 8 | 5 | 2 | 0 | 15 |
| 고급(15곡) | 4 | 6 | 5 | 0 | 15 |
| 합계 | 12 | 11 | 7 | 0 | 30 |

| 지표 | 결과 |
| --- | ---: |
| 판정 가능률 | 23/30 = 76.67% |
| 전체 30곡 기준 집단 라벨 일치율 | 14/30 = 46.67% |
| 판정 가능곡 기준 Accuracy | 14/23 = 60.87% |
| 판정 가능곡 기준 Balanced Accuracy | 0.6077 |
| 판정 가능곡 기준 Macro F1 | 0.6057 |
| 판정 가능곡의 불일치 | 9곡 |
| 미선별 / 품질 보류 | 7곡 / 0곡 |

판정 가능곡 혼동행렬(행: 수집 집단 X/O, 열: 판정 X/O)은 `[[6, 4], [5, 8]]`이다. 전체 기준 일치율은 미선별을 정분류로 세지 않으며, 판정 가능곡 정확도는 미선별 7곡을 분모에서 제외한다. 두 지표를 구분한다.

![System A 외부 30곡 집단별 판정 결과](../figures/system_a_external30.svg)

## 실행 환경 및 검증

팀장이 Windows 11, Python 3.12.10, FFmpeg 9.1 환경에서 실제 30곡을 실행했다. `xgboost-cpu==3.1.3` 단독 배포판 환경 및 scikit-learn 1.8.0에서 정상 실행되었다. 음원 추론 기록은 2026-12-03 19:31:10~19:34:21 KST이다. 패키지 버전, 모델·참조·코드·설정 해시는 [집계 JSON](summary.json)에 보존한다.

공개 집계 생성 시 내부 결과 ZIP을 다시 읽어 다음 사항을 확인했다.

- 예측표 SHA-256이 실행 기록과 일치하며, 30개 입력 파일 및 분석 PCM 해시가 각각 중복 없이 기록됨.
- 30개 분석 PCM 해시가 사전에 작성한 내부 공통 음원 매핑의 해시와 일치함. 이 대조는 본 집계 스크립트와 별도로 수행했으며 매핑은 공개하지 않음.
- 원격 코드 트리의 고정 소스 Git blob 14개가 실행 감사 기록과 일치함.
- 내부 모델 ZIP의 동결 RF/XGB 2개, 참조 782곡 및 calibration JSON 해시 일치.
- 저장 회귀 예측으로 1차 선별 30/30 재계산 일치. 판정된 23곡의 PCM 구간 일치 및 품질 조건 확인.
- 782곡 참조를 이용해 판정된 23곡의 각 ECDF 및 S를 재계산: 최대 S 절대차 0, O/X 불일치 0. 기존 집계와 일치.

이번 커밋은 실제 Windows 실행 결과의 검증·이관이다. 집계 작성 과정에서 새로운 음원 추론, 모델 학습 및 기준 재적합은 수행하지 않았다. 음원 준비와 추론 로그는 팀 내부에 유지한다.

## 재현 방법

기존 내부 모델 ZIP과 30초 참조 ZIP을 사용하며, 고정된 입력·추론 준비 방법은 [통합 시스템 실행 안내](../../integration/README_clip30.md)를 따른다. 팀 내부 제공 `line30_test_helper.py`는 두 원본 ZIP의 해시 고정, 공통 30초 WAV 준비 및 곡별 라벨 분리를 담당한다. 해당 도구에는 비공개 곡별 해시가 포함되므로 이 저장소에 추가하지 않는다.

Windows 실행 시 사용한 흐름(작업 폴더에서 실행, `26-2-3`은 저장소 폴더):

```powershell
py -3.12 line30_test_helper.py prepare
.\.venv-a\Scripts\python.exe .\26-2-3\integration\prepare_clip30_inputs.py --model-zip Repo_02_modeling_regression.zip --clip30-zip team3_clip30_reference_teamshare_20261203.zip
.\.venv-a\Scripts\python.exe .\26-2-3\integration\predict_clip30.py --manifest line30_input/audio_manifest.csv --audio-scope clip --output-dir system_a_run01
py -3.12 line30_test_helper.py score-a --predictions system_a_run01/predictions.csv --output system_a_evaluation
Compress-Archive -Path system_a_run01,system_a_evaluation -DestinationPath System_A_30곡_평가결과.zip
```

저장 결과 검증 및 공개 집계·그래프 재생성은 Python 표준 라이브러리만으로 가능하다. 저장소 루트에서:

```powershell
py -3.12 04_validation/system_a/aggregate_external30.py --result-zip "../System_A_30곡_평가결과.zip" --reference-zip "../team3_clip30_reference_teamshare_20261203.zip" --model-zip "../Repo_02_modeling_regression.zip" --repo-root . --output-dir 04_validation/local_only/system_a_reaggregate
```

`--repo-root`는 실행 당시의 고정 소스와 계약 바이트를 추가 검증한다. 원본 ZIP·개별 예측 CSV·파일명·PCM 해시 매핑·개인 PC 경로가 포함된 감사 기록은 공개하지 않는다. 집계 파일만 출력하며 기존 출력 디렉터리를 덮어쓰지 않는다.

## 해석과 후속 작업

현재 표본에서 System A는 수집 집단과 14곡에서 일치한다. 실제 음악의 초급 적합성이 검증되었거나 독립적인 최종 Test 정확도가 60.87%라고 주장할 수 없다. 선별·판별 단계의 문제를 구분해 보고하며, 이 결과만으로 기준을 변경하지 않는다.

[CNN 외부 평가(PR #14)](../../02_modeling/cnn/docs/EXTERNAL30_EVALUATION.md)는 별도 기록으로 보존한다. 현재 CNN의 집계만 확보되어 두 시스템의 곡별 분석 PCM을 대조하지 않았으므로 짝지은 공통 판정곡 비교 및 최종 시스템 선정은 후속 작업이다. 기존 수치의 단순 비교를 통제된 성능 비교로 표현하지 않는다.
