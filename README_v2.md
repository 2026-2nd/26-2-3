# Research V2 — 최종 연구 진입점

2026-12-04. 연구 통합 PR [#21](https://github.com/2026-2nd/26-2-3/pull/21) 병합 이후 [README.md](README.md)를 최종 안내로 사용한다. 원래 계획 문서(2026-12-02)는 [통합 기준 커밋의 원문](https://github.com/2026-2nd/26-2-3/blob/b596e51dd5b05180ddd35dc9af9d3bbb3b901301/README_v2.md)으로 보존한다.

| 구분 | 최종 상태 |
| --- | --- |
| EDA·지도학습 | 5,258곡, 15특성 + 2결측 표시, 아티스트 고정 분할; [회귀](02_modeling/regression/README.md) |
| 1차 | 동결 RF·XGB 모두 >0.50, OOF 교집합 2,270곡 |
| 2차 | 30초 동일 PCM, Train 782곡 참조, S ≤39.89769820971866 및 품질 조건; [기준식](03_classification/difficulty_rules/clip30/README.md) |
| 비교·선정 | 동일 PCM 30곡 비교, System A 선정; [근거](04_validation/system_comparison/README.md) |
| 응용 | 2곡 120조건 REMIX, 일반 음악 61곡 탐색 판정; [변형](05_remix/README.md) |
| 범위 | 2,270곡 전수 2차 판정·청중 검증·실제 인간 난이도 타당성 확인은 제외 또는 미완료. |

[제출용 안내](docs/SUBMISSION.md) · [연구 이력](docs/RESEARCH_HISTORY.md) · [현재 상태](docs/PROJECT_STATUS.md). 이전 전곡 S와 미채택 실험은 보존하며 원래 결과를 새 실행으로 덮어쓰지 않는다.
