# 실제 라인댄스 목록과 외부 점수 수집

수집일은 2026년 11월 17일 한국 시간이다. Danceability 값을 보고 곡을 고르지 않았다. 먼저 아래 세 제작자·장소의 공개 목록을 선정하고 모든 적격 항목을 수집한 뒤, 별도로 내려받은 Spotify Web API 공개 스냅숏과 연결했다. 원본 예측 모델의 출력은 이 점수 표에 사용하지 않았다.

## 수집한 목록

| 출처 | 실제 근거 | 수집 범위 | 항목 수 |
|---|---|---|---:|
| [Rocking Horse Bar and Grill / Steps and Sounds](https://stepsandsounds.com/line-dancing-at-the-rocking-horse-bar-grill/) | DJ가 공개한 주간 실제 재생 기록. `(L)`과 `(P)`로 라인댄스·파트너댄스를 구분한다. | 내려받은 페이지에 있는 모든 DJ history의 명시적 `(L)` 항목. 파트너댄스만 표시된 곡 제외. | 597 |
| [Renegades Country Bar and Grill](https://www.renegadeswpb.com/library/) | 장소 자체가 공개한 line dance library의 춤 이름·곡·아티스트 표. | 두 난이도 섹션의 곡·아티스트가 있는 행. circle dance와 다수 대체곡 표기는 별도 감사 기록. | 76 |
| [Loïc Lescoat line-dance tracker](https://www.loic.lescoat.me/linedance-tracker/) | 곡별 라인댄스 튜토리얼과 실제 음악 플레이리스트를 연결한 개인 목록. | 전체 표 302행. 여러 대체곡을 한 칸에 기재한 행은 정확 매칭 대상에서 제외. | 302 |

975회/행을 원시 곡명·아티스트 조합으로 중복 제거하면 462개 키가 된다. 이는 462개 녹음의 신원이 모두 확정되었다는 뜻이 아니다. 철자 차이와 협업 가수 표기 차이가 남아 있으며 모든 키를 보존하여 누락과 매칭을 감사할 수 있게 했다.

Loïc 페이지가 연결한 [Spotify 플레이리스트](https://open.spotify.com/playlist/1RIoKlZsye0xW3ZVpi8cQ9)의 공개 embed에서 82개 트랙 ID를 추가로 읽었다. 조회 시 제목은 `ww master wed`였다. 이 연결 목록은 같은 제작자 경로이며 네 번째 독립 제작자로 세지 않는다. 곡의 오디오 미리듣기 파일은 내려받지 않았다.

## 점수 자료와 연결 규칙

외부 점수는 [maharshipandya / spotify-tracks-dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset)의 실제 `danceability` 열이다. 원천 서비스는 Spotify Web API이며 다운로드한 CSV는 114,000행이다. 여러 장르 레이블과 재발매로 중복된 트랙이 존재하므로 같은 Spotify ID를 하나로 집계하고 장르는 합집합으로 보존했다. 파일 SHA-256은 `b202fa49909b2d5cef71a04b1d21243cfeb36414535f2ca9272aa646721177bd`이다. 라이선스·스냅숏 설명은 함께 제공한 데이터 카드와 수집 manifest를 따른다. 공개 스냅숏의 점수이며 2026년 현재 API에서 모든 곡을 재조회한 값으로 표현하지 않는다.

주 분석 표는 **32곡**이다. 6곡은 실제 플레이리스트에 있는 Spotify ID가 점수 데이터의 ID와 직접 일치한다. 나머지 26곡은 문장부호·대소문자·발음기호를 정규화한 곡명 및 호환되는 아티스트 표기가 같고, 내려받은 점수 자료 안에서 후보 Spotify ID가 하나인 경우이다. 이 26곡은 메타데이터 매칭이며 ISRC나 오디오 지문으로 녹음 버전을 검증한 결과가 아니다. 표에 `match_method`와 이 한계를 명시했다.

정규화는 Unicode 문자와 숫자를 보존한다. `live`, `remix`, `remaster`, `clean` 등 버전을 의미하는 문자열은 제거하지 않는다. `feat.`·`with` 괄호 표기는 모든 협업 아티스트가 원시 출처에도 명시되어 있는 경우에만 제한적으로 제거한다. 예를 들어 원시 목록에 Rema만 있는 `Calm Down`을 Selena Gomez가 참여한 버전에 연결하지 않는다. 서로 다른 후보 ID의 점수·길이 등이 충돌하면 주 분석에서 제외한다. `Cowboi Boogie - Line Dance - Big Mucci & Meechie`의 `Line Dance`는 DJ export의 추가 필드임을 원문에서 확인하여 실제 아티스트로 복구했고, 수정 이유를 기록했다.

별도 민감도 분석 표는 **41곡**이다. 주 분석 32곡에 더하여 곡명·아티스트가 일치하는 여러 재발매 ID 사이에서 길이와 14개 수치 필드가 모두 같은 9개 그룹을 추가했다. 각 그룹의 사전식 순서 첫 ID를 대표로 저장했다. 동일 API 숫자 서명은 같은 녹음을 시사하는 휴리스틱이며 오디오 지문 검증이 아니므로 이 9곡을 주 분석에 넣지 않았다. 점수가 서로 다른 버전을 임의 평균하거나 높은 점수의 버전을 선택하지 않았다.

## 파일과 재실행

`data/external/linedance_playlist_entries.csv`는 반복 재생을 포함한 원시 목록, `linedance_seed_tracks.csv`는 462개 원시 키, `linedance_match_audit.csv`는 각 키의 성공·미연결·모호한 버전 처리, `linedance_direct_id_audit.csv`는 82개 직접 ID의 결과이다. `linedance_matches.csv`와 `linedance_matches_sensitivity.csv`가 각각 주 분석과 민감도 분석 표다. `linedance_all_candidate_ids.csv`는 불확실한 후보도 포함하므로 일반 음악 대조군에서 이들을 제외하는 데 사용한다.

실험 폴더에서 다음 명령으로 저장된 사실 메타데이터를 다시 파싱하고 점수를 연결한다.

```bash
python src/collect_linedance.py
python src/collect_linedance_scores.py
```

현재 웹페이지를 다시 수집하려면 첫 명령에 `--refresh`, 두 번째 명령에 `--refresh-playlist`를 붙인다. 웹페이지·플레이리스트는 이후 변경될 수 있으므로 고정된 결과를 재현할 때는 기본 명령과 포함된 스냅숏을 사용한다. Renegades 페이지는 일반 HTTP 다운로드가 403을 반환하여 공개 웹 리더에서 읽은 표의 사실 필드를 보존했다. 해당 표 스냅숏의 재생성은 공개 리더로 직접 확인해야 하며, 인증·접근제한을 우회하지 않았다.

포함한 HTML 스냅숏은 곡명·아티스트·댄스 이름 등 필요한 표·재생 기록으로만 제한했다. 메뉴·홍보 문구·오디오 미리듣기 URL·브라우저의 일시적 상태는 제공 파일에서 제거했다. 각 출처의 URL, 수집일 및 해시는 `playlist_source_manifest.json`에 있다.

## 표본과 측정의 한계

세 경로를 사용했지만 영미권 country·pop 중심의 편의표본이다. 개인 큐레이터 목록과 실제 장소의 DJ 기록은 증거의 종류도 다르다. 반복 재생 횟수로 가중하지 않고 각 매칭곡을 한 번만 사용했으며, 장소·제작자별 결과는 별도로 확인해야 한다. 462개 원시 키 중 점수를 연결할 수 있는 곡만 분석되므로 데이터 스냅숏의 수록 시기·인기도·장르에 따른 가용성 편향이 크다. 매칭 실패가 라인댄스에 부적합함을 뜻하지 않는다.

주 분석 32곡 중 Loïc 경로에 포함된 곡은 **28곡**이다. Rocking Horse는 7곡, Renegades는 4곡이며 출처가 겹치므로 합계가 32를 넘는다. 세 출처를 조사했어도 최종 점수 분석이 세 제작자에게 고르게 분산된 것은 아니다. 아티스트별 bootstrap과 장르·인기도 대조군은 이러한 큐레이터 선택 편향을 제거하지 못한다. 직접 Spotify ID만 확실히 일치한 6곡의 별도 민감도 결과도 함께 봐야 한다.

주 분석 32곡의 대표 범위는 이 수집·매칭 표본의 경험적 범위다. 전체 라인댄스 음악의 보편적 허용 범위나 선곡 임계값으로 단정할 수 없다. Spotify 점수와 FMA의 Echo Nest 라벨은 0~1 척도를 공유하더라도 동일한 측정값으로 간주하지 않는다. 이 외부 표를 자체 모델의 정확도 검증 또는 FMA 추천 필터에 바로 사용하려면 별도 측정 비교가 필요하다.

## 조사했지만 사용하지 않은 경로

FCC 수업 playlist PDF 후보는 HTTP404, Heartbeat의 과거 playlist PDF는 HTTP404/홈페이지 전환으로 원본 확보에 실패했다. Martin Jaye의 공개 표는 라이브 가수의 공연 레퍼토리·춤 제안이어서 원곡 녹음과 공연 커버를 혼동할 여지가 있어 주 분석에서 제외했다. Tidal 연결 페이지는 읽을 수 있었지만 이 실험에 필요한 직접 음향 점수를 제공하지 않아 사용하지 않았다. 유료 데이터·로그인·유료 API를 필요로 하는 자료는 구매하거나 권한을 우회하지 않았다.
