# 공개 브랜치 자료 안내

이 브랜치의 초기 공개 범위는 코드 및 방법론 문서입니다. 아래 기존 문서가 언급하는 CSV, PNG, JSON/JSONL, 원본 음원 및 감사 로그는 공개 가능 범위 확인 전까지 이 브랜치에 포함하지 않습니다. 데이터가 없는 상태에서 전체 재현 및 검증 명령을 바로 실행할 수 없습니다. `docs/UPLOAD_SCOPE.md`를 먼저 확인하세요.

---

# 음원 재확보와 특성 추출 실행 방법

모델 학습을 재현할 때는 패키지에 포함된 CSV를 사용하면 되므로 MP3 재다운로드가 필요 없다.
음원에서 특성 계산까지 재현할 때 다음 절차를 실행한다. 원본 제공 ZIP의 코드는
`data/original/`에 보존되어 있고, 본 실행은 새로운 출력 파일만 작성한다.

## 실행

프로젝트 폴더에서 실행한다. Python 패키지는 프로젝트 `requirements.txt`를 설치하고,
시스템 FFmpeg와 curl이 필요하다. 공식 아카이브 전체를 다운로드하지 않는다.
ZIP 디렉터리와 선택한 멤버만 HTTP Range로 읽는다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/acquire_audio.py --workers 32 --new-candidates 500
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/extract_features_15.py --workers 6
python src/audit_audio_features.py --require-complete
```

두 번째 명령은 다운로드가 끝난 뒤 실행한다. 다운로드와 동시에 처리하려면 별도 터미널에서
다음과 같이 실행한다. `--watch`는 짧게 폴링하며, `--expected`개 처리 또는
`--idle-limit`초간 신규 파일이 없으면 종료한다. 실패한 파일도 처리 수에 포함한다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/extract_features_15.py --workers 6 --watch --expected 5758
```

캐시 기본 위치는 프로젝트의 상위 폴더 아래 `audio_cache/`이다. 다른 디스크를 쓰려면
첫 명령에 `--cache-dir /path/to/cache`, 두 번째에 `--audio-dir /path/to/cache/audio`를 지정한다.
검증 스크립트의 필수 감사는 프로젝트 CSV와 로그를 사용하며 캐시에 raw_tracks.csv가 없으면
해당 파일의 추가 SHA-256 재계산만 생략한다.

이미 공식 ZIP을 다운로드한 경우 다음 옵션으로 같은 루틴의 로컬 ZIP 멤버 읽기를 이용한다.

```bash
python src/acquire_audio.py --local-medium /path/fma_medium.zip --local-metadata /path/fma_metadata.zip
```

다운로드는 완료 파일을 재사용하며, 현재 코드에서는 캐시의 크기와 ZIP CRC도 대조한다.
특성 추출은 `feature_extraction.jsonl`에 기록된 ID를 재사용한다. 실패 항목을 재시도하려면
원본 오류 기록을 별도로 보존한 뒤 새로운 `--out` 경로에서 해당 음원만 추출하는 방식을 권장한다.
자동으로 실패를 성공으로 덮어쓰거나 새로운 음원을 대신 넣지 않는다.

## 원천과 검증

- 공식 코드와 원천 설명: https://github.com/mdeff/fma
- 음원 ZIP: https://os.unil.cloud.switch.ch/fma/fma_medium.zip
- 메타데이터 ZIP: https://os.unil.cloud.switch.ch/fma/fma_metadata.zip
- FMA Medium의 ZIP 디렉터리에서 MP3 25,000개를 확인한다.
- 기존 모델링 ID 5,258개와 신규 후보 ID 500개를 선택한다.
- 원본의 `acquire.py`를 불러와 HTTP Content-Range와 ZIP 멤버 CRC-32를 검증한다.
- 전체 ZIP의 SHA-1은 전체 아카이브를 받지 않았으므로 검증했다고 주장하지 않는다.
- 파일별 MP3 SHA-256은 다운로드와 특성 추출 양쪽에서 기록하고 서로 대조한다.
- 기존 5,258곡의 디코딩 PCM SHA-256은 제공된 `track_metadata.csv`와 대조한다.
- 원본13개와 라벨을 변경하지 않았는지 CSV를 다시 읽어 각 수치와 결측값을 정확히 대조한다.

`tracks.csv`와 `echonest.csv`의 SHA-256은 제공 데이터의 audit와 동일해야 한다.
현재 고정 원천의 SHA-256은 다음과 같다.

| 파일 | SHA-256 |
|---|---|
| tracks.csv | f73260fd112b8cd42bcd4f7c8918fc66b19d9d4c7b97f4faedce524b59e95d6b |
| echonest.csv | cc2f9f40d284731e8da56cd37bddde402d27e95754eacbef879efbee1eddd596 |
| raw_tracks.csv | b025dc407ed663c10a0e3fd03b7b98154674bab043dff3ed8883f255010f7147 |

특성 계산의 정의는 `docs/features.md`에 있고, 실제 실행 라이브러리/FFmpeg 버전은
`data/processed/feature_extraction_summary.json`에 있다. 원본13개를 재계산한 값에는
Float32 연산 순서와 기존 CSV 반올림에서 발생하는 미세한 차이가 있을 수 있다.
모델 학습용 CSV에는 원본13개를 그대로 보존한다.

## 신규 추천 후보의 고정 선택 기준

신규 후보는 기존 5,258개 track_id에 없으며, 기존 모델링 데이터에 나타난 1,622개
아티스트 ID에도 없는 곡으로 제한한다. FMA Medium에 포함되고 곡별 라이선스가
비어 있지 않은 행만 사용한다. 이 풀을 pandas `sample(frac=1, random_state=42)`로
섞은 뒤 아티스트별 첫 곡만 남기고 첫 500곡을 선택한다.

이 선택은 Danceability, 모델 예측값, 추출된 리듬값을 사용하지 않는다. 따라서 추천을
위한 후보 풀을 점수가 높거나 특정 구간에 있는 곡만으로 사전 구성하지 않았다.
이후 모델과 실제 라인댄스 음향 분포를 이용하는 순위 계산은 별도 추천 단계이다.

특성 추출 후 후보 PCM과 기존 모델링 PCM의 정확 중복, 후보들 사이의 정확 중복을
`data/processed/candidate_pcm_audit.csv`에서 확인한다. 이 검사는 재인코딩이나 다른
시작점의 근접 중복까지 찾아내는 음향 지문 검사가 아니다.

## 파일 위치

| 출력 | 내용 |
|---|---|
| data/external/fma_selected_metadata.csv | 모델링 5,258곡과 후보 500곡의 제목, 아티스트, 장르, 라이선스 원문/URL, 트랙 URL, ZIP 멤버, 수집 시각 |
| data/external/fma_candidate_metadata.csv | 후보 500곡의 같은 메타데이터 |
| data/external/fma_acquisition_manifest.json | 선택 규칙, seed, 원천 체크섬, 완료 시각, 획득 결과 |
| logs/audio_acquisition.jsonl | 각 MP3의 다운로드 결과, 해시, 오류 및 수집 시각 |
| data/processed/feature_extraction.jsonl | 음원별 실제 계산 결과와 실패 원인 |
| data/processed/feature_extraction_audit.csv | 위 로그의 CSV 형식 |
| data/processed/modeling_dataset_15.csv | 원본 13개를 보존하고 신규 2개를 연결한 모델링 표본 |
| data/processed/candidate_features_15.csv | 성공한 신규 후보의 15개 특성 |
| data/processed/feature_extraction_summary.json | 재계산 오차, PCM 일치, 환경/정의 요약 |
| data/processed/audio_feature_audit.json | 독립적인 최종 완전성 감사 결과 |
| data/processed/feature_quality_15.csv | 모델링/신규후보별 각 특성의 결측, 범위, 사분위수, 평균, 표준편차 |
| data/external/fma_audio_failures.csv | 실패 2곡의 제목/ID, 오류, 소스/라이선스, 다운로드 해시 |

공식 메타데이터는 CC BY 4.0이고, 음원 사용조건은 각 행의 아티스트 선택 라이선스를 따른다.
곡별 FMA URL은 2017년 원천 메타데이터에 수록된 주소이다. 현재 개별 페이지가 모두
접속 가능한지는 검증하지 않았으며, 음원 재현의 기준은 공식 ZIP과 멤버 경로이다.
MP3와 대용량 원천 CSV는 패키지에 포함하지 않고 다운로드 코드와 실제 추출 결과를 제공한다.

## 이번 실제 실행 결과

2026년 11월 17일 한국 시간 기준으로 선택한 5,758개 MP3를 모두 공식 ZIP에서 확보했다.
다운로드 총량은 5,475,292,515 bytes이고 다운로드 실패는 0건이다. 전체 5,258개 모델링
음원은 성공적으로 처리했고, 제공된 PCM SHA-256과 5,258개 모두 일치했다.
원본 13개와 Danceability 라벨은 최종 15개 CSV에서도 수치와 결측이 정확히 보존되었다.

신규 후보 500곡 중 498곡이 추출에 성공했다. 이 498곡과 기존 모델링 사이의 track_id,
artist_id, 정확한 PCM 중복은 0이고, 후보 내부의 정확한 PCM 중복도 0이었다.
나머지 2곡은 공식 ZIP 멤버 CRC가 통과한 파일에서 FFmpeg 디코딩 오류가 발생했다.
오류를 무시하고 손상 구간을 건너뛰거나 다른 곡으로 대체하지 않았다.

| FMA ID | 곡명 | 아티스트 | 제외 사유 |
|---:|---|---|---|
| 143992 | Go To Hell | Hurry Up | 연속된 MPEG 오디오 프레임을 찾을 수 없어 입력 파일을 열지 못함 |
| 98568 | Lifted ft Kyle Dion and Shizzy Sixx | Hi-Rez | MP3 패킷 디코딩 중 invalid data 오류; 기존과 동일한 FFmpeg -xerror 조건에서 제외 |

새로운 모델링 CSV SHA-256은
`8fdebc2bfd2d596789cf43b89b671e17d498fcabb7a3a51d80d69a567c5cd6d3`이다.
모델별 성능 평가나 Test 데이터에 대한 예측은 이 음원 획득/특성 감사 스크립트에서 수행하지 않는다.

## 외부 라인댄스 음원에 동일한 계산 적용

합법적으로 확보한 25초 이상 음원을 폴더에 놓고 다음과 같이 실행할 수 있다.
MP3, WAV, FLAC, OGG, M4A, AAC를 지원하며 FFmpeg로 동일한 mono22,050Hz/최대30초
변환을 적용한다. 파일명 확장자를 제외한 부분이 고유 ID가 되어야 한다.
**전곡**인 경우 먼저 `docs/features.md`의 FMA 공식 중앙30초 선택 규칙을 적용한다.
이 CLI 자체는 입력 파일의 처음부터 최대30초를 디코딩하므로, 전곡을 그대로 넘겨 중앙
구간이 자동으로 선택된다고 생각하면 안 된다. 이미 FMA30초 클립인 파일은 재절단하지 않는다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/extract_features_15.py --external --audio-dir /path/to/legal_audio --out data/processed/linedance_audio --workers 4
```

25초 미만 프리뷰를 늘리거나 반복하여 맞추지 않는다. 음량 정규화, 시간 늘리기,
곡 변형을 하지 않는다. 원곡과 프리뷰의 시작 시점 차이는 이 설정으로 제거되지 않으므로
외부 비교에서는 별도의 표본/도메인 차이로 보고해야 한다.
