# 라인댄스 음원 확보와 음향 참조 사례

확인일: 2026-11-17 (Asia/Seoul). 이 문서는 외부 Danceability 주분석 표본과 **별도로** 수집한 실제 음원 사례를 기록한다.

## 최종 확보 현황

실제 라인댄스 사용과 아티스트가 제공한 무료 다운로드를 모두 확인하고 파일까지 확보한 음원은 **1곡**이다. Andreas Linden의 **Show It Off**이며, 2020년 8월 발표된 안무 **Five Together**에 사용되었다. 안무는 64 count, 4 wall, Intermediate이고, Dirk Leibing, Gudrun Schneider, Sascha Wolf, Silvia Schill, Tobias Jentzsch가 공동 안무하였다.

- 실제 곡 단위 안무 및 아티스트 무료 다운로드 링크: <https://www.copperknob.co.uk/stepsheets/TS7KN8J/five-together>
- 아티스트 공식 약력의 무료 발표 및 Five Together 사용 확인: <https://www.djandreaslinden.de/biografie/>
- 해당 안무가 직접 연결한 다운로드: <https://www.dropbox.com/s/59nkv56mu6x23i9/Andreas%20Linden%20-%20Show%20it%20off.mp3?dl=1>

정확한 URL, 파일 해시, 음원 길이, 절단 위치, 처리 시각, 취득 상태는 `data/external/linedance_audio_manifest.csv` 및 같은 이름의 JSON에 있다. 원본 MP3는 3,252,206 bytes, FFprobe 길이 203.000813초, SHA256 `10444a83142d9237593fd46e78aec666ee0d397a5481a00070edeac0b706519d`이다.

무료 다운로드 제공은 Creative Commons 이용허락이나 재배포 허락과 같지 않다. 아티스트가 제공한 파일을 연구용 로컬 캐시에 취득하여 수치 특성을 계산했고, 원본·절단 음원은 배포용 프로젝트에 넣지 않았다. 본 자료는 원곡 소유권이나 일반적 재배포 권리를 주장하지 않는다.

## FMA와 같은 중앙 30초 처리

FMA 공식 생성 코드 `creation.py`는 30초보다 긴 원곡을 중앙에서 30초 절단한다. 원곡의 전체 초 단위 길이를 사용하여 시작점을 `duration // 2 - 15`로 정하고, `ffmpeg -i 원곡 -ss 시작점 -t 30 -acodec copy 절단곡`으로 만든다. 출처: <https://github.com/mdeff/fma/blob/master/creation.py>.

이 사례의 시작점은 **86초**이다. 동일한 MP3 stream-copy 절단 후 공통 추출기 `src/extract_features_15.py`를 적용하였다. 해당 추출기는 원래 FMA와 같은 모노, 22,050 Hz, 최대 30초, FFT 2,048, hop 512 등의 설정을 사용한다. 완성된 주분석 특성 파일은 `data/processed/linedance_audio/all_audio_features_15.csv`이다. MP3 프레임 경계로 인해 절단 파일의 컨테이너 길이가 정확히 30.000초와 약간 다를 수 있으므로 실제 디코딩에서는 공통 추출기의 30초 제한을 적용한다.

도입부 선택의 영향을 구분하기 위해 **처음 30초** 특성도 `data/processed/linedance_audio_first30/all_audio_features_15.csv`에 별도로 보존하였다. 중앙 구간과 처음 구간은 별개의 노래가 아니므로 표본 수를 2로 세지 않는다.

실행 예:

```bash
python src/collect_linedance_audio.py --cache ../linedance_audio_cache
```

`ffmpeg`와 `ffprobe`가 필요하다. 다운로드 링크가 미래에 사라질 수 있으며, 이 경우 음원 재배포 대신 manifest의 해시와 취득 결과를 확인한다.

## 해석 범위

이 음원은 합법적 다운로드의 접근 가능성과 실제 안무 근거로 선택한 **편의 표본 1곡**이다. Danceability 값이나 음향 특성 값을 먼저 보고 선택하지 않았다. 그러나 1곡으로 라인댄스 음악 전체의 평균, 분산, 대표 구간, 일반 음악과의 통계적 차이를 추정할 수는 없다. 이를 이용한 FMA 후보 선정은 **Show It Off라는 특정 사례와의 음향 유사도에 따른 탐색적 청취 후보**이다. 라인댄스 적합성을 검증한 추천이나 여러 실제 라인댄스 곡의 공통 특성을 학습한 결과로 표현해서는 안 된다.

이 사례는 외부 Spotify Danceability 점수가 확보된 주분석 32곡과 겹치지 않는다. 따라서 이 1곡의 자체 예측값과 Spotify 실측값을 비교한 외부 성능 평가를 수행하지 않는다. 외부 점수 코호트와 음향 사례 코호트의 표본 차이를 유지한다.

## 접근 실패 및 제외 경로

세부 URL·상태는 `data/external/linedance_audio_acquisition_audit.csv`에 기록하였다. 다음 사항은 파일 취득 실패 또는 자료의 조건에 따른 제외를 의미하며, 해당 곡이 라인댄스에 부적합하다는 뜻이 아니다.

- **Gary Leonard:** 공식 사이트가 무료 다운로드와 두 곡의 실제 안무를 공개하였다. 그러나 정적 페이지의 음악 위젯에서 다운로드 파일을 확보하지 못했다. 공개 페이지 자산 요청도 403을 반환했다. 인증 우회나 숨겨진 스트림 추출을 하지 않았다.
- **Gary Perkins / Chris Kenward:** Thank You와 Angel On My Shoulder의 무료 제공 및 안무 근거는 확인했지만 현재 배포 사이트에서 503/403을 반환하였다.
- **Paul Bailey, Carl Richards, Alan Gregory:** 과거 무료 음원과 실제 안무가 확인되지만 기존 공식 사이트가 503이거나 현재 사이트에 사용 가능한 다운로드 링크가 없었다. Alan Gregory의 ReverbNation 페이지는 403이었다.
- **Big Mucci, DJ Cochise, MCPuppet:** 아티스트 SoundClick 페이지가 무료 다운로드와 안무를 명시하지만 실제 접근에서 403 또는 빈 응답을 받았다.
- **Dave Sheriff:** 다수의 안무가 과거 무료 제공을 언급하지만 현재 공식 사이트에서 유효한 무료 파일을 확인하지 못했다. 기간 한정 과거 제공을 현재 허락으로 가정하지 않았다.
- **Rick Hays:** 공식 무료 MP3는 있으나 곡 단위 실제 라인댄스 안무·수업 사용을 확인하지 못했으므로 양성 참조곡으로 넣지 않았다.
- **UCWDC 공식 대회 편집 음악:** 공개 다운로드 링크가 있지만 <https://ucwdc.org/general-resources/music-indemnification/>에서 원곡의 합법적인 구매·보유를 다운로드 조건으로 명시한다. 원곡 보유를 확인할 수 없어 파일을 다운로드하지 않았다. 대한라인댄스협회가 연결한 동일 대회 파일도 이 조건을 무시하지 않았다.
- **WorldCDF / Scooter Lee:** 회원 또는 특정 전문 사용자에게 제한된 다운로드이므로 접근 자격을 가정하지 않았다.
- **상업 서비스 미리듣기:** 스트리밍 가능한 미리듣기를 저장·분석 허가로 간주하지 않았다. Spotify/Apple/YouTube 음원을 추출하거나 녹음하지 않았다.

검색 결과에 음악 파일이 존재한다는 사실만으로 저작권자의 제공 또는 실제 라인댄스 사용이 검증되지는 않는다. 이 원칙 때문에 음향 사례 표본은 1곡으로 제한되었다. 후속 연구에서는 팀원이 보유한 합법적 원곡이나 아티스트의 추가 허락을 받아 여러 아티스트의 표본을 확보한 뒤 동일한 추출 코드를 실행해야 한다.
