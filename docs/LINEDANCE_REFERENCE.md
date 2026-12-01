# 라인댄스 외부 점수와 음향 유사도 추천

## 반영 범위

2026-12-01: 기존 FMA_LineDance_Project.zip에서 소스 8개, 방법론 문서 3개, 비식별 집계 결과 11개를 원래 경로로 이관했다. 22개 모두 원본 Git blob SHA-1과 동일하다. 원본 문서에서 "포함"을 언급하는 자료는 당시 팀 내부 ZIP 기준이며, 이 공개 저장소에는 곡별 입력, HTML 원본, 곡별 추천·예측, 모델 바이너리 및 음원을 넣지 않았다. 이번 브랜치에는 기존 결과를 덮어쓰지 않고 원본 집계표를 그대로 보존한다.

## 기존 실험 결과

| 항목 | 결과 |
| --- | --- |
| 외부 점수 주 분석 | 라인댄스 32곡, 참조 81,069곡, 장르·인기도 매칭 160곡 |
| 라인댄스 관측 중앙값 / IQR | 0.6845 / 0.61625–0.79675 |
| Brown–Forsythe 분산 비교, 전체 참조군 | Holm 보정 p=0.0133527422 |
| Brown–Forsythe 분산 비교, 매칭 대조군 | Holm 보정 p=0.0845733933 |
| 매칭 대조군과 분포 차이 | KS 보정 p=0.0000464100, Mann–Whitney 보정 p=0.0000272471 |
| Spotify/Echo Nest 비교 | Train/Validation에서 6개 메타데이터 대응; 평균 절대 차이 약 0.05987, 척도 동일성 미확립 |
| 음향 추천 | 참조 1곡, 신규 후보 498곡, 상위 20곡 |
| 구간 민감도(중앙 정규화 고정) | 상위 20곡 교집합 2곡, Jaccard 2/38, 전체 순위 Spearman 0.821778 |

외부 점수는 2026-11-17에 확보한 역사적 Spotify Web API 스냅숏이다. 32곡 중 28곡이 한 큐레이터 경로에 포함되며, 26곡은 녹음 버전이 완전히 확인되지 않은 메타데이터 매칭이다. 매칭 비교군의 실제 라인댄스 사용 여부는 알 수 없다. 매칭된 세 검정의 Holm 보정은 각 비교 내에서만 적용되며, 의존성을 통제한 인과 추정이 아니다. 분포 차이와 집중 가설은 별개의 주장이다. 매칭 대조군과의 분산 차이는 유의수준 0.05에서 충분한 근거를 확보하지 못했다.

음향 추천은 Spotify 점수 범위를 FMA 모델로 옮기지 않고, FMA Train으로 적합한 15특성 Mahalanobis 거리와 주요 6특성 SHAP 가중 거리의 정규화된 평균을 사용한다. Danceability 예측값은 순위에 사용하지 않는다. 음향 참조곡이 한 곡이므로 일반화된 적합도 추천 모델이나 검증된 임계값으로 표현하지 않는다.

## 공개 결과 확인

[요약 노트북](../notebooks/03_linedance_reference/summary.ipynb)은 집계 CSV만 읽고 표와 그림 2개를 표시한다. 새 모델을 학습하거나 추천을 다시 계산하지 않는다.

- [외부 점수 수집·매칭](external_sources_ko.md)
- [실제 음향 참조 확보](linedance_audio_sources_ko.md)
- [구간 민감도 원본 기록](recommendation_window_sensitivity.md)
- [원본 집계 결과](../results/external/)
- [추천 요약](../results/recommendations/)
- [민감도 집계표](../results/recommendation_window_sensitivity/window_ranking_metrics.csv)

## 기존 입력으로 재실행

기존 팀 내부 FMA 패키지의 원래 입력 경로와 모델을 그대로 복원한다. 원본 해시는 [reference_input_sha256.csv](reference_input_sha256.csv) 및 [FMA_MODELING](FMA_MODELING.md)을 참고한다. 필요한 SHAP 메타데이터와 곡별 파일은 기존 패키지에 있으며 공개본에는 보류한다. 원본과 분리한 복사본에서만 실행한다.

```powershell
python src/analyze_external.py
python src/compare_measurement_sources.py
python src/recommend.py
python src/recommend_window_sensitivity.py
```

수집 파이프라인이 필요한 경우 기존 스냅숏과 출처 문서에 따라 collect_spotify.py, collect_linedance.py, collect_linedance_scores.py를 사용한다. 음향 참조 수집은 이용 조건 확인과 로컬 파일 준비를 전제로 collect_linedance_audio.py를 사용한다. 이번 이관에서 외부 웹사이트를 재수집하거나 음원을 다시 다운로드하지 않았다.

## 2026-12-01 실제 검증

- 원본 22개 파일 바이트 비교 및 Git 객체 해시 대조; Python 8개 구문 검사 통과.
- 기존 원본 ZIP을 별도 폴더에 풀어 위 분석 명령 4개 모두 정상 종료.
- 기존/재실행 집계 CSV 7개 수치 대조(상대 허용오차 1e-8, 절대 1e-10) 일치, 집계 JSON 4개 내용 일치.
- 추천 후보 498곡의 전체 순위 및 상위 20곡 ID 순서 일치. 후보 거리 및 동결 모델 예측값의 저장 CSV 비교 최대 절대차 0.0.
- 구간 민감도 중심 구간 거리 재계산 최대 절대 오차 4.440892098500626e-16. 원본 모델 학습·선택을 다시 수행하지 않음.
- 공개 집계표만 사용한 요약 노트북의 코드 셀 2개를 새 Jupyter 커널에서 실행하고 그림 2개 표시 확인.
- 검증 환경 Python 3.13.5, numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0, matplotlib 3.10.8, xgboost 3.1.3, joblib 1.5.3, lxml 6.1.1. 기존 학습 환경(Python 3.12.14)과 구분한다.

모든 원본 코드·곡별 데이터의 전체 공개 및 새 원음원 취득부터의 재현은 수행하지 않았다. 실험의 부정적 결과를 숨기지 않고 최종 보고서의 연구 발전 과정에 포함한다.
