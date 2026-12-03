# PR #11 리뷰 반영 — XGBoost 배포명 호환성

2026-12-03. PR #11에서 진호님이 발견한 설치 명세와 실행 전 버전 검사 불일치를 같은 작업 브랜치에서 수정한다.

## 변경 범위

- 기존 requirements의 xgboost-cpu==3.1.3을 유지한다. Python 모듈 xgboost의 실제 __version__을 검사하며 배포 패키지 이름만으로 실행을 거부하지 않는다.
- 기존 scikit-learn 1.8.0 및 XGBoost 3.1.3 고정 버전 검사, 모델 해시 검사는 유지한다.
- audit에는 실행 모듈 버전과 설치된 두 배포 패키지의 메타데이터 버전을 별도로 기록한다.
- 기존 predict.py의 새 Git blob 해시를 clip30 계약에 반영한다. 다른 원본 코드·모델·참조·경계·특성 정의는 변경하지 않는다.
- 두 배포판을 동시에 설치할 필요가 없다.

## 실제 실행 검증

환경: Linux / Python 3.13.5 / scikit-learn 1.8.0 / xgboost 3.1.3 / pandas 2.2.3 / joblib 1.5.3.

- 수정된 predict.py의 sha256, model_package_version, load_models, predict_features, package_versions 함수 정의를 AST로 그대로 추출하고 실제 계약 JSON, 의존성, 모델 파일과 함께 격리 실행했다. 새 test_model_versions.py의 테스트 4/4 통과.
- 설치 메타데이터에서 xgboost 이름이 없고 xgboost-cpu만 있는 상황을 모의했다. 기존 metadata.version("xgboost")의 실패와 수정 후 실제 동결 모델 2개 로딩 성공을 확인했다. 설치된 실제 런타임은 xgboost 3.1.3이다.
- 고정 EDA 입력과 기존 split에서 Test 783곡을 선택해 동결 RF/XGB 모델로 다시 예측하고 팀 저장 결과와 대조했다. RF 최대 절대차 3.3306690738754696e-16, XGB 2.973403934181107e-08. 각 모델의 strict > 0.50 선별 불일치 0건.
- 이 작업에서는 모델·기준 재학습, 전체 통합 테스트 21개의 재실행, 실제 xgboost-cpu 단독 신규 설치, Windows/Python 3.12 전수 검증, REMIX 원음 재생성은 하지 않았다.

완전한 저장소에서 추가 테스트를 실행하는 명령:

    python -m unittest discover -s integration/tests -p test_model_versions.py -v
    python -m unittest discover -s integration/tests -v

기존 verification_clip30.json은 최초 구현의 검증 기록으로 보존한다. 이번 수정에 대한 최종 리뷰·승인·병합은 팀원이 수행한다.
