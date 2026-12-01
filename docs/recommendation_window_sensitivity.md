# 참조 음원 구간에 따른 추천 민감도

동일한 실제 라인댄스 사용곡 **Andreas Linden — Show It Off**의 중앙 30초와 첫 30초를
각각 참조했을 때, 상위 20곡의 교집합은 **2곡**이었다. 추천이 단일 참조곡의 구간 선택에
민감하다는 실제 진단 결과다. 이 결과를 이용해 최종 참조 구간이나 추천 목록을 다시 고르지 않았다.
주된 추천 결과는 사전에 정한 FMA 방식의 중앙 30초를 그대로 사용한다.

## 비교 조건

참조 녹음은 1곡이다. 중앙 구간은 FMA 생성 코드의 방식에 따라 원곡의 약 86초 지점에서
30초를 잘랐고, 보조 구간은 원곡 처음부터 30초를 사용했다. 두 구간 모두 동일한 mono
22,050 Hz 전처리와 15개 특성 추출을 적용했다.

후보는 동일한 FMA 498곡이다. 원래 추천 실행의 FMA Train 3,678곡으로 적합한 중앙값
대체, RobustScaler 및 LedoitWolf 공분산을 같은 방식으로 재현했다. 최종 모델의
Validation SHAP 누적 80% 규칙으로 선정한 주요 6개 특성과 그 가중치를 그대로 사용했다.
Danceability 예측 모델은 재학습하거나 재선정하지 않았고, Echo Nest 예측값도 기존 후보
결과에서 재사용했다. 외부 Spotify 점수는 순위 계산에 넣지 않았다.

주분석에서는 중앙 30초를 기준으로 계산한 두 거리의 학습 표본 중앙값까지 고정했다.
따라서 참조 구간이 바뀌는 효과만 비교했다. 보조 분석에서는 원래 추천 공식대로 첫 30초의
학습 표본 대비 거리 중앙값을 다시 계산했다. 어느 분석도 Test 성능이나 적합도 정답을
사용한 모델 선택이 아니다.

## 실제 결과

| 지표 | 중앙 구간 정규화 상수를 고정한 주분석 | 참조 구간별로 정규화한 보조 분석 |
|---|---:|---:|
| 같은 후보 수 | 498 | 498 |
| 상위 20곡 교집합 | 2 | 2 |
| 상위 20곡 중 유지 비율 | 10% | 10% |
| 상위 20곡 Jaccard | 0.052632 | 0.052632 |
| 전체 498곡 순위 Spearman | 0.821778 | 0.823575 |
| 순위 절대 변화 중앙값 | 43 | 43 |
| 순위 절대 변화 최댓값 | 377 | 378 |

Jaccard는 교집합 2곡을 합집합 38곡으로 나눈 값이다. 전체 후보 순위의 상관이 약 0.82여도
상위 20곡의 안정성이 높다는 뜻은 아니다. 이 사례에서는 순위 상단의 구성이 크게 달라졌다.
참조곡이 1곡이므로 이 값을 전체 라인댄스 음악이나 다른 참조곡에 일반화할 수 없다.
순위 상관은 기술 통계로 제시하며 모집단에 대한 유의확률은 보고하지 않는다.

예를 들어 중앙 구간과 첫 구간의 RMS 평균은 각각 약 0.2743과 0.1488, 저역 파워 비율은
약 0.7988과 0.3434, 박자 선명도는 약 0.5255와 0.3212였다. 이런 차이가 실제로 존재하므로
음향 유사도에 기반한 후보 목록을 강사의 청취·안무 검토 없이 확정 추천으로 해석하기 어렵다.
각 변수에 의한 순위 변화의 인과적 기여도를 분해한 결과는 아니다.

원래 중앙 구간 점수를 재계산한 최대 절대 오차는 4.44×10^-16이었다. 입력 CSV,
최종 모델, SHAP와 주 추천 결과 파일의 SHA-256이 실행 전후 동일한지도 확인했다.

## 실행과 파일

최종 모델과 기본 추천 결과를 만든 뒤 실행한다.

```bash
python src/recommend_window_sensitivity.py
```

| 파일 | 내용 |
|---|---|
| results/recommendation_window_sensitivity/window_sensitivity_summary.json | 조건, 결과, 원본 점수 재현 오차, 입력 해시와 수정 없음 확인 |
| results/recommendation_window_sensitivity/window_ranking_metrics.csv | 두 정규화 조건의 겹침·Jaccard·순위 변화 지표 |
| results/recommendation_window_sensitivity/candidate_rank_comparison.csv | 동일한 498곡의 중앙 구간·첫 구간 순위와 거리 |
| results/recommendation_window_sensitivity/reference_15_feature_window_differences.csv | 15개 특성의 실제 두 구간 값, 차이 및 Train 스케일로 표시한 차이 |
| results/recommendation_window_sensitivity/first30_top20_fixed_center30_normalization.csv | 주 민감도 분석의 첫 구간 상위 20곡; 최종 추천 목록과 구별 |
| figures/recommendation_window_sensitivity.png | 특성 변화와 전체 후보 순위 산점도 |

`window_sensitivity_summary.json`의 `metrics[0]`이 주분석이고 `metrics[1]`이 보조 분석이다.
주 추천 목록은 `results/recommendations/recommended_20.csv`에 보존한다.
