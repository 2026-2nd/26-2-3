# 30초 S 기준 검증 기록

실행일: 2026-12-03 (한국시간). Linux·Python 3.12.16·FFmpeg 7.1.5에서 실행했다. 의존성과 해시는 [집계 JSON](validation_summary.json)에 기록했다.

## 실제 음원 적용

기존 EDA와 같은 FMA Medium 원음 901개에 새 30초 추출기를 실행했다. 901개 모두 이전 CNN 입력에 사용한 30초 PCM 해시와 일치했다. 입력을 복제·늘이거나 97개 박을 강제로 만든 것이 아니다.

| 항목 | 결과 |
| --- | ---: |
| 실제 음원 입력 | 901곡 |
| 같은 30초 PCM에 기존 97박 품질 조건 적용 | 판정 입력 적격 1곡 |
| 새 17박 조건·기존 간격 품질·세 유한 특성 | 판정 입력 적격 899곡 |
| 초급 O | 308곡 |
| 초급 X | 591곡 |
| 보류 | 템포 추정 불가 2곡 |

**899/901 = 99.78%는 기술적 처리 가능 비율**이다. 사람 난이도·모델 분류 정확도·전체 FMA 적용률을 뜻하지 않는다. 이번 독립 라벨 실행에는 회귀 예측을 사용하지 않았고 `selection_policy=none`으로 표시했다.

이 901곡은 과거 전곡 특성 품질을 통과한 가용 집합이다. 전체 5,258곡에서 무작위 추출한 집합이 아니므로 높은 처리 비율을 전체 선별곡에 보장하지 않는다.

## 새 참조·경계

| 고정 분할 | 가용 곡 | 초급 O | 초급 X | 보류 | 참조에 사용 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 784 | 261 | 521 | 2 | 782 |
| Validation | 117 | 47 | 70 | 0 | 0 |
| Test | 0 | 0 | 0 | 0 | 0 |

기존 5,258곡의 아티스트 단위 split 파일을 그대로 사용했다. 새 Train 참조 782곡의 특성별 ECDF로 S를 구하고, 그 S의 1/3 선형 분위수 **39.89769820971866**을 경계로 동결했다. Validation·Test로 경계·가중치·최소 박 수를 선택하지 않았다. 이 실행에서는 모델 성능을 평가하지 않았다.

참조 SHA-256:

```text
d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7
```

## 실제 수행한 기능 검증

| 검사 | 결과 |
| --- | --- |
| 새 추출기 테스트 | 21개 통과 |
| 새 계산·라벨·교정 계약 테스트 | 25개 통과 |
| 기존 S 계산기 회귀 테스트 | 18개 통과 |
| Mac 업로드 도우미 Git fixture 테스트 | 10개 통과, Linux에서 실행 |
| 합계 | 74개 통과 |

확인 범위는 동일 PCM의 세 특성 비트 단위 일치, 16/17/97개 박 경계, 불규칙 간격 보류, 구간 선택·무패딩, Train 외 값 변경이 교정에 영향 없음, ECDF 동률·반올림 전 경계, strict >0.50, `top_both` 충돌, 결측·보류, 행·셀 보존, BOM, 설정·참조·교정 해시, 출력 덮어쓰기 방지다.

실제 동결 참조를 읽고 **가상의 회귀 예측 6행**을 넣은 CLI 연결 검사도 실행했다. 판정 2행, 미선별 1행, 보류 3행이 예상대로 생성됐고 원래 문자열·순서·BOM을 보존했다. 이는 인터페이스 검사이며 실제 RF/XGBoost 추론 결과가 아니다.

실행 명령:

```bash
python3 clip30/extract.py --manifest audio_901.csv --audio-scope clip --workers 4 --output features_901.csv --audit extraction_audit_901.json
python3 clip30/calibrate.py --features features_901.csv --splits splits.csv --reference-out reference_30s.csv --calibration-out calibration_30s.json
python3 clip30/classify.py --features features_901.csv --reference reference_30s.csv --features-only --output labels_901.csv --audit label_audit_901.json
```

경로는 실행 기록을 읽기 위한 상대 파일명이다. 저장소 루트의 그대로 복사 가능한 실제 명령은 [README](../README.md)를 따른다. 교정 후 JSON과 해시를 동결한 다음 라벨링했다. 보류 2곡 때문에 추출·라벨링 종료 코드는 2이며 결과 CSV·감사 파일은 정상 생성됐다.

## 기존 결과 보존과 버전 영향

기존 `feature_extraction.py`, `extract_features.py`, `difficulty_scoring.py`, `classify_difficulty.py`, `specification/rule_config.json`, `specification/CRITERIA.md`의 바이트가 기준 커밋과 동일함을 확인했다. 기존 801곡 참조와 경계는 수정하지 않았다.

공통 판정 가능 899곡에서 구버전 **전곡 기반 라벨**과 새 **30초 기반 라벨**이 754곡(83.87%) 일치하고 145곡에서 달랐다. 분석 구간·참조 모집단·경계가 바뀐 영향이며 정확도로 해석하지 않는다. 이전 CNN checkpoint와 결과는 구버전 라벨의 결과로 보존한다. 이번 작업은 CNN·RF·XGBoost를 재학습하거나 추론하지 않았다.

## 최신 2,270곡과 통합모델 연결

원격 `feat/v2-integration` @ `e5a5db8888d63cb53ba9cc27dc226d294aabfc5f`까지 읽어 확인했다. 공개 집계에는 strict >0.50 OOF 선별 2,270곡이 있지만 해당 곡별 `all_predictions_oof.csv`는 로컬 전용이라 공개 저장소에 없다. 제공된 구형 모델 ZIP의 예측 숫자에 >0.50을 적용하면 2,244곡으로 최신 집계와 다르므로 대체하지 않았다.

따라서 **최신 선별 2,270곡 중 몇 곡이 라벨링되는지는 아직 미실행**이다. 팀원이 그 2,270곡을 만든 동일 OOF CSV로 `classify.py --predictions ...`를 실행하고 `selected_by_numeric_threshold`, `labeled_among_selected`, `hold_among_selected`, O/X·보류 사유 수를 보고해야 한다. 동결 최종 모델을 새로 실행해 얻은 집합이 OOF 2,270곡과 같다고 가정하지 않는다.

현재 System A는 기존 전곡 추출기·801곡 참조를 직접 부른다. 새 파일의 추가만으로 전환되지 않으며 팀원이 채택 후 명시적으로 연결해야 한다. 이미 난이도 열이 포함된 통합 출력은 원시 회귀 CSV와 구분한다.

## 미검증 범위

전체 FMA 5,258곡·최신 선별 2,270곡 전수 처리, 외부 라인댄스 약 30곡 비교, 사람 난이도 검증, 새 라벨의 RF/XGBoost/CNN 학습, 실제 Mac 기기 실행은 수행하지 않았다. 코드·처리율 검증을 이들 검증으로 표현하지 않는다.
