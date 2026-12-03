# CNN 30초 S 라벨 개발 검증 (실제 실행 결과)

- 라벨: `beginner_binary_clip30_v1`, 참조 SHA-256: `d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7`
- Train: 782곡, Validation: 117곡, 독립 Test 평가: **미실행**
- Epochs: 19, 선택 Epoch: 14 (Validation macro-F1 기준)
- Validation Accuracy: 0.6837606837606838
- Validation Balanced Accuracy: 0.6693009118541033
- Validation Macro F1: 0.6698695950583391
- Validation ROC-AUC: N/A

위 결과는 **고정 S 규칙의 대리 라벨을 CNN이 얼마나 예측하는지**에 관한 개발 검증이며, 실제 사람의 춤 난이도 정확도나 최종 독립 Test 성능이 아니다.
