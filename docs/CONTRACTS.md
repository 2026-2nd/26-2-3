# 데이터·실험 공통 계약

기존 실험을 바꾸지 않고 통합하기 위한 고정 기준. 상세 명세는 features.md 및 원본 코드가 우선한다.

| 항목 | FMA 본실험 |
| --- | --- |
| 행/ID | 실제 FMA Medium 클립 1곡 / track_id |
| 표본 | 5,258곡, 1,622 아티스트 |
| 정답 | Echo Nest danceability |
| 피처 | 기존 13개 + percussive_energy_ratio, beat_clarity |
| 분석 음원 | mono 22,050 Hz, 최대 30초, 최소 25초, FFmpeg |
| 프레임 | Hann 2,048 / hop 512, 중심 패딩 없음 |
| 고정 분할 | Train 3,678 / Validation 797 / Test 783, 아티스트 교집합 0 |
| 결측 | tempo_bpm 142, beat_regularity 152; Train 중앙값 대치 |
| 전처리 | 필요한 표준화 등은 Train에서만 fit |
| seed | 42 |
| 선택 | Validation MAE 최소, Test로 튜닝하지 않음 |
| 평가 | MAE, RMSE, R² |
| 최종 모델 | XGBoost B15, 기존 동결 모델; 동일 파일인지 해시 확인 |

피처 순서(정답·ID 제외): tempo_bpm, beat_regularity, onset_density, onset_strength_mean, rms_mean, rms_std, low_band_power_ratio, spectral_centroid_mean, spectral_bandwidth_mean, spectral_rolloff_mean, zero_crossing_rate_mean, spectral_flatness_mean, mfcc2_mean, percussive_energy_ratio, beat_clarity. 정확한 정의는 features.md를 따른다.

## 응용 실험

- Sprint 표본 93곡, 초급/고급 각 15곡, 기타 라인댄스 15곡, 발라드/댄스/힙합 각 16곡.
- 난이도 비교 30곡, 선곡 비교 46곡, 각 7개 리듬 특성 기반 5-fold CV. 실제 기존 fold와 선택 피처는 원본 스크립트/결과 파일로 고정한다. 여기서 새 분할이나 특성 세트를 생성하지 않는다.
- Linedancer 2017 가이드는 안무 난이도 기준이며, 수집 집단의 라벨을 자동 보증하지 않는다. 개별 안무 확인 상태를 기록한다.
- 16곡 × 3 변형 조건: regular_light (합성 드럼 RMS 목표 12%), regular_strong (28%), shuffled_strong_control (28%). 원곡 수준의 RMS로 보정, 재생 속도/음높이 유지. 동결 FMA 모델 평가.
- 교차검증과 독립 Test를 구분하고, 예측 점수와 실제 춤 적합성도 구분한다.

## 변경 및 재현 원칙

입력 해시·코드 버전·분할 ID·피처 순서·환경·실제 명령·지표를 기록한다. 기존 결과는 덮어쓰지 않는다. 계약 변경은 영향받는 코드와 결과를 새 버전으로 관리하고 팀원과 협의한다. 원본 ID와 캐시 일치 문제는 재현성 수정 브랜치에서 검증한다.
