# 공개 브랜치 자료 안내

이 브랜치의 초기 공개 범위는 코드 및 방법론 문서입니다. 아래 기존 문서가 언급하는 CSV, PNG, JSON/JSONL, 원본 음원 및 감사 로그는 공개 가능 범위 확인 전까지 이 브랜치에 포함하지 않습니다. 데이터가 없는 상태에서 전체 재현 및 검증 명령을 바로 실행할 수 없습니다. `docs/UPLOAD_SCOPE.md`를 먼저 확인하세요.

---

# 3팀 FMA Danceability 모델링 데이터

`modeling_dataset.csv`의 한 행은 FMA Medium의 실제 MP3 한 곡이다. 입력은 이 MP3를 디코딩하여 직접 계산한 13개 음향 특성이고, 정답은 같은 `track_id`의 Echo Nest Danceability 점수다. 모델 결과 파일은 포함하지 않는다.

## 이번 데이터의 실제 집계

- 전체 FMA Medium MP3: **25,000개**. 정답·메타데이터와 연결한 후보: **5,281곡**.
- 최종 모델링 표본: **5,258곡 / 1,622명(고유 아티스트 ID 기준) / 13개 음향 특성**.
- 처리 상태: ok 5,258곡, missing_track_license 22곡, excluded 1곡.
- 분할: test 783곡 (265 아티스트 ID), train 3,678곡 (1,093 아티스트 ID), validation 797곡 (264 아티스트 ID). 아티스트 ID 교집합 0.
- 결측: BPM 142곡, 박자 규칙성 152곡. 나머지 11개 특성과 정답에는 결측이 없다.
- 최종 CSV 정답 5,258개 원본 대조, 실제 MP3 8곡 재추출 일치 확인.
- Train에서 추정 BPM과 Danceability의 Spearman 상관: -0.065 (BPM 유효 3,571곡). 모델 성능 지표가 아니다.

## 먼저 읽을 파일

| 파일 | 목적 |
|---|---|
| modeling_dataset.csv | `track_id` + 숫자 입력 13개 + 정답 `danceability` |
| splits.csv | 공통 `track_id` → `train / validation / test` |
| track_metadata.csv | 아티스트 ID, 장르, 곡별 라이선스 원문, ZIP 내부 경로, 음원 길이, PCM 해시. 모델 입력 금지 |
| extraction_audit.csv | 이번 처리 대상별 성공·실패·중복 및 제외 사유 |
| candidate_inventory.csv | Medium MP3 목록 및 메타데이터에 연결된 전체 후보. 특성 추출 완료 목록이 아님 |
| dataset_audit.json | 집계, 결측, 점수 분포, 분할 크기, 메타데이터 해시, 실행 환경 |
| feature_quality.csv | 입력 열별 결측 수·비율과 범위 |
| split_summary.csv | 분할별 곡 수·아티스트 수 |
| pipeline/ | 후보 확보, 특성 추출, 분할·CSV 생성, CSV 검증 코드 |

## 학습 시 지켜야 할 것

- `track_id`는 조인 전용이고 `danceability`가 y다. 입력은 나머지 13개 수치 열이다. 메타데이터, 분할명, 다른 Echo Nest 값은 입력에 넣지 않는다.
- `splits.csv`를 `track_id`로 1:1 연결한다. 모델마다 다시 랜덤 분할하지 않는다. 아티스트 단위로 분리했다. 이전 48곡 파일럿에서 확인한 아티스트는 이 데이터에 포함될 경우 train에만 둔다.
- BPM과 규칙성이 공란이면 신뢰할 만한 추정치를 확보하지 못한 경우다. 0으로 변환하지 않는다. train 중앙값으로 대체하고 validation/test는 그 값으로 변환한다. 선형회귀·MLP의 표준화도 train에만 적합한다.
- 공란인 BPM은 추천 결과에서 ‘BPM 미확인’으로 표시하거나 BPM 필터 대상에서 제외한다. 모델 학습용으로 대체한 값을 측정 BPM으로 표시하지 않는다.
- 모델 선택·튜닝은 validation으로 한다. test는 설정을 동결한 뒤 최종 비교에만 사용한다. 이 패키지의 test로 모델을 학습하거나 성능을 조회하지 않았다.
- 다음 버전으로 표본을 추가할 경우 모델 비교를 시작하기 전에 데이터와 split을 다시 고정한다. 한 실험표 안에 서로 다른 CSV 버전의 지표를 섞지 않는다.

## 원천과 처리 기준

- 원천: Michaël Defferrard 외, *FMA: A Dataset for Music Analysis* (ISMIR 2017). 공식 저장소: https://github.com/mdeff/fma
- MP3 원본: https://os.unil.cloud.switch.ch/fma/fma_medium.zip
- 라벨·메타데이터 원본: https://os.unil.cloud.switch.ch/fma/fma_metadata.zip 안의 `tracks.csv`, `echonest.csv` (Danceability).
- 실제 수집일: 2026-11-10 (한국 시간). 예비 수집일과 별개다. ZIP 디렉터리와 필요한 멤버만 내려받아 ZIP 멤버 CRC 및 HTTP 바이트 범위를 확인했다. 전체 ZIP을 받지 않았으므로 전체 아카이브 SHA-1 검증은 수행하지 않았다. 실제로 읽은 두 메타데이터 CSV의 SHA-256은 `dataset_audit.json`에 있다.
- FMA 공식 README에 따르면 메타데이터는 CC BY 4.0으로 배포되고 음원은 아티스트가 선택한 라이선스를 따른다. 곡별 표기를 `track_metadata.csv`에 보존했고, 곡별 표기가 비어 있는 경우 모델링 표본에서 제외했다. 이 패키지에는 MP3가 없다.
- 25,000개 MP3의 실제 목록을 확인하고 두 메타데이터를 `track_id`로 결합했다. 후보 집계에는 FMA 공식 특성 CSV를 필터로 쓰지 않았다. 제안서의 예비 3,164곡과 정의가 동일하다고 가정할 수 없다.
- FFmpeg로 원본 MP3를 mono 22,050 Hz PCM으로 디코딩했다. 최대 30초를 사용하고 25초 미만·디코딩 오류·유효하지 않은 파형·거의 무음을 제외했다. 곡별 최대 진폭 정규화는 하지 않았다.
- 정규화한 PCM이 아니라 **같은 디코딩 설정으로 얻은 PCM 바이트**의 SHA-256이 같은 경우 정확 중복으로 판단했다. 재인코딩·다른 편집·다른 시작점에 대한 음향 지문 수준의 근접 중복 검사는 수행하지 않았다.
- Danceability는 Echo Nest의 곡 단위 대리 지표다. 30초 클립에서 계산한 값과 기준 라벨이 분석한 구간이 일치한다고 확인된 것은 아니다. 실제 춤 난이도·개인 취향·인기도로 해석하지 않는다. FMA 중 정답이 있는 곡의 표본이며 전체 음악으로 일반화하기 어렵다.

## 13개 특성의 정확한 정의

Hann 창 2,048샘플, hop 512, 패딩 없는 프레임을 사용했다. 스펙트럼 통계는 파워 기준이며 64개 삼각형 멜 필터를 사용했다.

| 열 | 정의 |
|---|---|
| tempo_bpm | 양의 log-mel 스펙트럼 변화량의 자기상관에서 55–200 BPM 범위의 주기 추정. 약한 주기 및 보간 후 범위 밖 값은 공란 |
| beat_regularity | 추정 주기 주변의 onset들을 연결해 선택한 박자 간격의 1/(1+CV). 간격이 4개 미만이거나 BPM 추정이 유효하지 않으면 공란 |
| onset_density | 검출된 onset 개수 / 실제 분석 길이(초) |
| onset_strength_mean | 프레임 사이의 양의 log-mel 변화 평균을 시간 방향으로 평균 |
| rms_mean | 창을 곱하기 전 프레임 PCM RMS의 평균 |
| rms_std | 프레임 PCM RMS의 표준편차(ddof=0) |
| low_band_power_ratio | 20–200 Hz STFT 파워 합 / 전체 STFT 파워 합 |
| spectral_centroid_mean | 유효 프레임별 파워 가중 평균 주파수의 평균(Hz) |
| spectral_bandwidth_mean | 파워 가중 중심 주변 주파수 표준편차의 프레임 평균(Hz) |
| spectral_rolloff_mean | 누적 파워가 85%에 도달하는 주파수의 평균(Hz) |
| zero_crossing_rate_mean | 프레임의 연속 PCM 샘플 중 부호가 바뀐 비율의 평균 |
| spectral_flatness_mean | 프레임별 파워 기하평균/산술평균의 평균 |
| mfcc2_mean | log-mel 파워에 직교 DCT-II를 적용한 두 번째 계수(인덱스 1)의 평균 |

BPM은 자동 추정값이므로 절반/두 배로 잡힐 수 있다. 별도 수동 정답으로 BPM 정확도를 검증한 것은 아니다.

## 재현

Python과 라이브러리 버전은 `dataset_audit.json` 참고. Linux에서는 `curl`과 FFmpeg가 필요하다. 전체 후보를 재구축하려면 `--limit`과 `--prefix`를 생략한다. 이미 공식 ZIP을 받았으면 acquire에 `--local-metadata /path/fma_metadata.zip --local-medium /path/fma_medium.zip` 옵션을 사용할 수 있다. 현재 버전을 정확히 재현하려면 아래의 실제 선택 범위와 옵션을 사용한다. 라이브러리 실행 환경이 다르면 부동소수점 값이나 디코더 출력이 소폭 달라질 수 있다.

```bash
cd pipeline
python -m pip install -r requirements.txt
python acquire.py --workers 20
OPENBLAS_NUM_THREADS=1 python extract_features.py --workers 6
python export_dataset.py ../reproduced
python validate_dataset.py ../reproduced
python verify_sources.py ../reproduced
python profile_train.py ../reproduced
```

## 팀원용 로딩 예시

```python
import pandas as pd

d = pd.read_csv("modeling_dataset.csv")
split = pd.read_csv("splits.csv")
feature_cols = d.columns.difference(["track_id", "danceability"], sort=False)
d = d.merge(split, on="track_id", validate="one_to_one")
train = d.loc[d["split"].eq("train")]
validation = d.loc[d["split"].eq("validation")]
X_train, y_train = train[feature_cols], train["danceability"]
X_valid, y_valid = validation[feature_cols], validation["danceability"]
```

`train_profile.png`의 주황색 두 곡은 ‘비슷한 추정 BPM에서도 점수가 달라질 수 있다’를 보여주려고 학습 데이터에서 차이가 큰 예를 골라 표시했다. 대표 표본이나 모델 성능의 증거가 아니다. 본실험에서는 Dummy와 13개 특성 모델을 비교하고, 팀이 원한다면 같은 분할에서 BPM 1개만 쓰는 기준을 별도로 비교한다.
