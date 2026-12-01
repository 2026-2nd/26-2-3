# 팀 협업 및 Git 운영

## 역할

팀원은 실제 구현·검토·의사결정과 PR 관리를 담당한다. Pro와 연결이는 사용자에게 배정받은 범위에서 자료 정리, 코드 작업, 검증과 브랜치 커밋을 지원한다. 세부 개인 담당은 팀원 협의 후 확정한다.

## 브랜치

| 이름 | 작업 | 병합 |
| --- | --- | --- |
| main | 검토된 제출본 | 직접 push 금지 |
| feature/eda | FMA EDA (PR #1 병합 완료) | 완료 |
| feature/project-structure | README 및 공통 규칙·구조 (PR #2 병합) | 완료 |
| feature/fma-modeling | 13/15특성 회귀 모델링 (PR #3 병합) | 완료 |
| feature/linedance-reference | 외부 분포 및 추천 (PR #4 병합) | 완료 |
| feature/linedance-classification | 난이도 집단 분류; 입력 사전 검증 완료, 원본 분류 이관 미완료 | 원본 검증 후 팀원 검토 |
| feature/audio-transformation | 음원 변형·평가 | 팀원 검토 후 |
| fix/reproducibility | 재현성과 오류 수정 | 팀원 검토 후 |
| feature/final-report | 최종 보고서 및 발표 | 팀원 검토 후 |
| archive/fma-initial-20261110 | 초기 연구 자료 | 미병합 |
| experiment/danceability-concentration | 고급 15곡 집중 가설 | 미병합 |
| experiment/d4-cohort-comparison | D4·93곡 비교 탐색 | 미병합 |

후속 feature 브랜치는 원칙적으로 선행 작업이 병합된 최신 main에서 생성한다. 위 목록은 계획이며 실제 존재하는 브랜치는 GitHub에서 확인한다.

## 작업 절차

1. 저장소와 브랜치 상태를 조회하고 다른 작업자와 수정 범위를 조율한다.
2. 별도 브랜치에서 실제 변경을 의미 있는 커밋으로 기록한다. 이전 실험을 지금 이관하는 경우 이관 작업임을 표시한다.
3. 관련 검증을 수행하고 미검증 범위 및 실제 결과를 기록한다.
4. 작업 완료 후 팀원이 PR 양식에 따라 직접 PR을 만들고 다른 팀원이 실제 검토한다.
5. 검토 후 팀원이 직접 병합한다. 가능하면 merge commit으로 이력을 유지한다.
6. 병합·미병합 브랜치는 연구 기록을 위해 보존한다. 결정/상태 문서를 갱신한다.

AI는 PR 생성·리뷰·승인·Merge를 하지 않는다. 임의 force push, 브랜치 삭제, 권한/공개 범위 변경 금지. 팀원 검토 기록을 사후에 꾸며내지 않는다.
