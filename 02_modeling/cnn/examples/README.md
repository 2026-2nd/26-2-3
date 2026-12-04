# 입력 양식

CSV 예시는 헤더만 포함한다. 실제 곡·정답·성능을 꾸며 넣지 않았다. 실행용 파일은 `../local_only/inputs/` 같은 비공개 위치에서 작성한다.

| 파일 | 용도 |
| --- | --- |
| `audio_manifest.example.csv` | 로컬 음원 목록. `fetch_cnn_audio.py`가 실제 파일 경로·해시를 자동으로 만들 수 있다. |
| `external_manifest.example.csv` | 추후 외부 곡 스펙트로그램 추출. `split=external`, `decision_status=external`, `source_kind=full_track`을 사용한다. |
| `external_evaluation.example.csv` | 모델 입력과 분리한 수집 집단 라벨. O=1, X=0, 원래 라벨 출처와 이전 연구 사용 여부를 기록한다. |
| `integrated_predictions.example.csv` | 민상님 통합 판정 결과와 비교할 때 받을 표. 실제 모델 실행 출력만 사용한다. |

외부 manifest의 `beginner_binary`, `rule_version`, `label_version`, `reference_sha256`, `feature_protocol`은 비워 둔다. 추출 단계에서는 정답을 넣지 않고, 후속 비교 단계에서 평가 CSV와 track_id로 연결한다. `expected_source_sha256`은 원음 파일 해시를 알면 적고, `expected_pcm_sha256`에는 전체 음원 PCM 해시를 넣지 않는다. CNN용으로 선택한 30초 구간의 PCM 기대 해시가 있을 때만 적는다.

`used_in_rule_development`는 `true` 또는 `false`다. 기존 초급/고급 30곡은 이전 탐색에 사용된 이력을 보존한다. `collection_label`은 음악 난이도의 검증된 정답이라는 뜻이 아니다.

통합 판정 결과가 `hold` 또는 `not_selected`이면 `beginner_binary`는 비워 둔다. 이를 0으로 바꾸지 않는다. 두 모델의 입력 원음이 동일한 버전인지 `source_sha256`으로 확인한다.
