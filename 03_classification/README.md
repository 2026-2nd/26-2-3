# 03. 초급 라인댄스 음악 적합성 판별

담당: 문헌 기반 기준식 설계 팀원.

1차 후보 선별은 예측 Danceability > 0.50을 잠정 사용하며 비교 기준 0.59~0.60을 기록할 수 있다. 2차는 Linedancer의 Guide to Line Dance Level Definitions (2017) 기반 자체 점수화 및 규칙을 적용하여 초급 O/X를 판정한다.

대상 등급(Absolute Beginner / Beginner), 수치화 방법, 변수 정의, 정규화, 가중치, 결측 처리, 판정 경계와 근거를 기록한다. 문헌에 직접 명시된 조건과 팀의 자체 설계를 구분한다. 음악 자체의 적합성 판별이며 안무 난이도 분류와 동일하지 않다.

최종 검증용 30곡을 기준식 최적화에 사용하지 않는다. 기준식이 확정되면 코드, 환경, 테스트 방법 및 공개 가능한 집계 결과를 반영한다.

## 고정 S 기준과 특성 추출 — 2026-12-03 추가

[기준 및 추출 모듈](difficulty_rules/README.md)에 초급/초급X 명세와 전체 음원 3특성 추출기를 추가한다. S 공식·801곡 고정 참조·초급 경계 40.31072270772645는 기존 전달본을 유지한다. 문헌에서 제시한 공식 임계값이 아닌 팀의 잠정 규칙이다.

`tempo_bpm`은 기존 15특성에 포함되지만 전체 음원용 값을 별도로 사용한다. `pulse_clarity`와 `onbeat_support_deficit`는 별도 지표다. 97개 검출 박 조건 때문에 일반적인 30초 클립은 보류될 수 있으며, 이번 작업에서 조건을 완화하지 않는다.

이번 범위는 기준 이관·특성 추출 코드·합성 신호 구현 검증이다. RF·XGBoost·CNN 학습/추론, 실제 음악 전체 라벨링, 사람 난이도 검증 및 중지된 1,200곡 작업은 수행하지 않는다. 실행 방법과 검증 한계는 모듈 문서를 따른다.

세 특성을 선택한 이유와 PDF·기존 회귀 결과의 연결은 [선택 근거](difficulty_rules/docs/FEATURE_SELECTION_RATIONALE.md)에 기록한다.

## 고정 S 계산·이진 판정 실행 코드 — 2026-12-03 추가 보완

기존 기준과 추출기에 [classify_difficulty.py](difficulty_rules/classify_difficulty.py)를 연결했다. 팀원의 기존 회귀 예측 CSV와 전체 음원 3특성 CSV를 `track_id`로 결합하여 고정 S 및 초급/초급X(O/X)를 출력한다. 참조 801곡·기존 수식·경계값은 그대로이며, 모델 학습/추론은 포함하지 않는다. [실행 및 입출력 계약](difficulty_rules/docs/SCORING.md) · [추가 검증 범위](difficulty_rules/docs/SCORING_VALIDATION.md).
