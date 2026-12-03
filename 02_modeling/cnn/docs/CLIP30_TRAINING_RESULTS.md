# CNN 30초 S 라벨 개발 검증 (실제 실행 결과)

- 라벨: `beginner_binary_clip30_v1`, 참조 SHA-256: `d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7`
- Train: 782곡, Validation: 117곡, 독립 Test 평가: **미실행**
- Epochs: 19, 선택 Epoch: 14 (Validation macro-F1 기준)
- Validation Accuracy: 0.6837606837606838
- Validation Balanced Accuracy: 0.6693009118541033
- Validation Macro F1: 0.6698695950583391
- Validation ROC-AUC: 미계산(N/A). 현재 `training_utils.py`의 `binary_metrics()` 및 `train.py` 평가 경로에 ROC-AUC 계산이 구현되지 않았다. ROC-AUC가 정의 불가능했다는 의미가 아니며, 이번 실행에서는 해당 지표를 산출하지 않았다.

위 결과는 **고정 S 규칙의 대리 라벨을 CNN이 얼마나 예측하는지**에 관한 개발 검증이며, 실제 사람의 춤 난이도 정확도나 최종 독립 Test 성능이 아니다.

## 이전 CNN 결과와의 비교 제한

기존 전체 음원 S 라벨 CNN에서 보고한 Accuracy 약 70.9%와 이번 30초 S 라벨 CNN의 Accuracy 약 68.4%는 서로 다른 라벨 버전과 참조 기준에 대한 결과다. 동일한 정답 정의의 통제된 비교가 아니므로 수치 차이를 모델 성능 차이로 해석하지 않는다.
