# S 라벨 프로토콜 변경 및 재학습 필요성

| 항목 | 기존 CNN 개발 | 새 CNN 개발 |
|---|---|---|
| 정답 생성 | 전체 길이 음원 / 참조 801 | 30초 클립 / Train 참조 782 |
| 초급 경계 | 40.31072270772645 | 39.89769820971866 |
| 최소 박 | 97 | 17 |
| 라벨 | O 297, X 604 (901) | O 308, X 591 (899), 보류 2 |
| CNN 아키텍처 | 16/32/64 convolution | 동일 |
| 스펙트로그램 | 22,050Hz, 128-mel 30초 | 동일 |
| 검증 결과 | 이전 기준에서 보고한 Accuracy 약 70.9% | 재학습 완료: Validation Accuracy 0.6838, Macro F1 0.6699 (117곡, best epoch 14) |

기존 학습 checkpoint는 이전 라벨 버전을 반영하므로 수정 없이 새 S 기준 모델이라고 표기하면 안 된다. Train에서만 정규화를 fit, Validation으로 checkpoint 선택, 고정 Test 미사용을 유지한다.

기준: `three_feature_equalweight_ecdf_clip30_v1` / `beginner_binary_clip30_v1` / SHA `d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7`.

새 라벨 데이터는 팀 내부 보관한다. `.gitignore`를 준수하고 이미지/개인정보/저작권 제약을 검토한다.

## 결과 비교 주의

기존 전체 음원 S 라벨 CNN과 현재 30초 S 라벨 CNN은 라벨 정의와 참조 분포가 서로 다르므로 Accuracy 70.9%와 68.4%를 직접 비교해 모델 성능이 향상 또는 저하됐다고 결론 내리지 않는다. 새 모델의 독립 Test 평가는 수행하지 않았다.
