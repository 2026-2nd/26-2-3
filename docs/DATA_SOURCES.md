# 데이터 출처 및 사용 범위

| 자료 | 출처/근거 | 용도 및 상태 |
| --- | --- | --- |
| FMA Medium | https://github.com/mdeff/fma | 원본 음악 클립; 곡별 라이선스 확인 |
| FMA 음원 ZIP | https://os.unil.cloud.switch.ch/fma/fma_medium.zip | 기존 연구에서 필요한 멤버 확보 |
| FMA 메타데이터 | https://os.unil.cloud.switch.ch/fma/fma_metadata.zip | tracks.csv, echonest.csv, Echo Nest Danceability |
| 외부 Spotify 점수 및 라인댄스 플레이리스트 | 원본 FMA 통합 패키지의 수집 기록 | 동일 출처 비교용; 정확한 개별 출처 및 사용 조건 후속 검토 |
| 초급/고급 및 기타 음악 ZIP | 팀이 제공한 음원 | 로컬 실험 입력; 원본 출처/다운로드일/재배포 조건 확인 필요 |
| Linedancer 가이드 | https://www.linedancermagazine.com/levels.php | 안무 난이도 정의 참고; Guide to Line Dance Level Definitions, July 2017 |

FMA 원본 데이터 README에는 실제 수집일 2026-11-10(한국 시간), 메타데이터 CC BY 4.0 및 곡별 음원 라이선스가 기록되어 있다. 기존 상세 기록은 [원본 데이터 명세](../data/original/data/README_ko.md)와 [음원 확보 기록](audio_acquisition.md)을 우선한다.

외부 점수와 FMA Echo Nest 점수를 동일 척도라고 가정하지 않는다. 라인댄스 음원 라벨은 출처 및 안무 확인 여부를 별도로 관리한다. 추가 수집 데이터 사용 승인 여부는 실제 팀원/담당 교수의 기록으로 확인한다.

## 공개 범위

현재 공개 저장소에 원본/변형 상업 음원, 개인정보, 인증 정보, 재배포 조건 미확인 자료를 넣지 않는다. 곡별 파일명·CSV·로그·노트북 출력에도 개인 연락처가 포함될 수 있으므로 공개 전 점검한다. 파생 데이터, 그래프, 모델의 공개 여부는 팀원과 출처 조건을 확인한 뒤 결정한다. 기존 공개 범위: [UPLOAD_SCOPE](UPLOAD_SCOPE.md).

## 외부 출처의 상세 근거

[외부 점수 수집·매칭 원본 문서](external_sources_ko.md), [실제 음향 참조 확보 원본 문서](linedance_audio_sources_ko.md), [기존 입력 파일 해시](reference_input_sha256.csv)를 참고한다. 외부 점수 주 분석 32곡과 실제 음향 참조 1곡은 서로 다른 표본이다. 이용 조건이 확정되지 않은 원본 스냅숏은 공개하지 않는다.
