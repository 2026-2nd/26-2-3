# S 규칙용 음향 특성 3개 추출 안내

2026-12-03 · 추출 버전 `legacy_full_audio_three_features_v1`

## 1. 기존 15개 특성과의 관계

**`tempo_bpm`은 기존 15개에 포함되지만, `pulse_clarity`와 `onbeat_support_deficit`는 포함되지 않는다.** 이 모듈은 기존 15개 특성이나 회귀 모델을 변경하지 않고, 초급/초급X 규칙에 필요한 세 열을 별도 CSV로 만든다.

| 이번 S 입력 | 기존 15개에 포함? | 이번 모듈에서 별도로 추출하는 이유 |
|---|---|---|
| `tempo_bpm` | 포함 | 기존 모델은 최대 30초 구간을 사용한다. S는 과거 전체 길이 음원에서 구한 템포와 고정 참조표를 사용하므로 같은 이름만으로 값을 대체할 수 없다. |
| `pulse_clarity` | 미포함 | 기존 `beat_clarity`와 onset 계산, 자기상관 탐색 범위, 결측 처리가 다르다. |
| `onbeat_support_deficit` | 미포함 | 검출 박 주변의 상대적 강세 부족을 계산하는 별도 지표다. `beat_regularity`나 `onset_strength_mean`으로 대체할 수 없다. |

확인한 저장소 기준: `research-v2`의 `683b7324873f76fe6acd69bbae96a174cbe77d8e`. 근거는 [기존 특성 계약](../../../docs/CONTRACTS.md), [15특성 정의](../../../docs/features.md), [기존 추출기](../../../src/extract_features_15.py)다.

현재 15개 이름은 `tempo_bpm`, `beat_regularity`, `onset_density`, `onset_strength_mean`, `rms_mean`, `rms_std`, `low_band_power_ratio`, `spectral_centroid_mean`, `spectral_bandwidth_mean`, `spectral_rolloff_mean`, `zero_crossing_rate_mean`, `spectral_flatness_mean`, `mfcc2_mean`, `percussive_energy_ratio`, `beat_clarity`다. 이번 모듈의 세 열을 기존 모델 입력 목록에 자동으로 추가하지 않는다.

## 2. 입력과 출력

**로컬 음원 → 전체 길이 디코딩 → 세 특성 및 품질 상태 CSV**를 만든다. 음악 다운로드, RF·XGBoost·CNN 학습/추론, S 점수 계산 및 라벨 부여는 이 추출기의 기능이 아니다. 라벨 기준은 [기준 명세](../specification/CRITERIA.md)를 따른다.

| 파일 | 역할 |
|---|---|
| `feature_extraction.py` | 전체 음원 디코딩, 세 특성 계산, 박 격자 품질 상태 |
| `extract_features.py` | 음원 목록 CSV를 읽고 특성 CSV와 로컬 실행 감사 JSON을 작성하는 진입점 |
| `requirements-extraction.txt` | 이 추출기의 별도 의존성 |
| `specification/CRITERIA.md`, `rule_config.json` | 기존 초급/초급X 판정 기준과 설정 |
| `tests/test_extraction.py` | 합성 신호·파일 처리의 구현 검증 |

### 입력 목록

UTF-8 CSV의 열은 정확히 `track_id,audio_path` 두 개다.

```csv
track_id,audio_path
demo_song_001,audio/song_001.mp3
demo_song_002,audio/song_002.wav
```

상대 음원 경로는 **manifest CSV가 있는 폴더**를 기준으로 해석한다. 절대 경로도 가능하다. 예를 들어 manifest를 `local_only/audio_manifest.csv`에 두었다면 위 음원은 `local_only/audio/song_001.mp3`에 둔다. 쉼표가 있는 경로는 표준 CSV 방식으로 큰따옴표로 감싼다. 실제 모델 결과와 연결하려면 팀원이 사용하는 `track_id`와 맞춘다.

`000002`, `2`, `2.0` 같은 숫자 ID는 중복 검사에서 같은 ID로 취급하지만, 출력 CSV의 원래 ID 표기는 보존한다. URL로 음원을 수집하는 기능은 없다. 사용 가능한 로컬 전체 음원을 제공한다.

### 출력 열

| 열 | 의미 |
|---|---|
| `track_id` | 입력 목록의 곡 식별자 |
| `tempo_bpm`, `pulse_clarity`, `onbeat_support_deficit` | 기존 S에 사용할 세 음향 특성 |
| `status` | 추출 상태 `ok` / `hold` / `error` |
| `grid_status`, `grid_reason` | 박 격자 상태와 보류 사유 |
| `reason` | 결측·무음·디코딩 실패 등 기술적 사유 코드 |
| `detected_bpm`, `n_beats` | 부족도용 박 추적기의 템포와 박 표시 수. `detected_bpm`은 S의 `tempo_bpm`과 다름 |
| `duration_seconds` | 실제로 디코딩한 파일 전체 길이 |
| `pcm_sha256` | 디코딩된 PCM 해시 |
| `feature_protocol`, `extractor_version` | 분석 프로토콜과 구현 버전 |

값을 구하지 못한 특성은 빈칸으로 남긴다. 모델 학습용 결측 대치를 이 단계에서 적용하지 않는다. 파일 하나가 실패해도 해당 ID의 상태 행을 남기고 나머지 파일을 처리한다.

감사 JSON에는 입력 목록·음원·PCM·코드·출력의 해시, 실제 실행 환경, 행별 상태를 기록한다. **원본 경로와 상세 예외가 포함되므로 감사 JSON과 곡별 CSV는 로컬에 보관한다.** 원본 PCM과 비교할 과거 해시를 이 실행에 공급하지 않았으므로, 새로 해시를 기록했다는 것만으로 과거 원음과 일치한다고 표현하지 않는다.

## 3. 디코딩 조건

| 항목 | 조건 |
|---|---|
| 음원 범위 | 제공 파일의 **전체 길이**, 30초 자르기 없음 |
| 오디오 스트림 | 첫 번째 오디오 스트림 |
| 샘플레이트·채널 | 22,050Hz, 모노 |
| PCM | little-endian float32 |
| 디코더 | FFmpeg, `-nostdin -xerror -threads 1` |
| 음량 처리 | 추가 정규화·압축·속도 변경 없음 |
| 기본 품질 확인 | 25초 미만, 비유한 PCM, 거의 무음은 보류 |

FFmpeg가 처리할 수 있는 MP3/WAV/FLAC 등의 로컬 파일을 사용할 수 있다. 이번 실행 검증은 생성한 WAV와 합성 PCM을 사용했으며, 모든 코덱·운영체제를 검증한 것은 아니다.

**이미 30초로 잘린 FMA Medium 클립을 입력하면 전체 파일을 읽어도 30초다.** 이 코드가 잘린 부분을 복원하거나 더 긴 음원을 찾아주지는 않는다.

## 4. 세 특성은 어떻게 계산하는가

### 4.1 `tempo_bpm`: 기존 전체 음원 템포

1. FFT 2,048, hop 512, periodic Hann 창으로 패딩 없이 프레임을 만든다.
2. 기존 코드의 64개 HTK mel 삼각 필터와 dB 전력으로 onset을 만든다. onset은 프레임 간 양의 dB 변화 평균이다.
3. onset 평균을 제거한 자기상관의 국소 최댓값 중 55–200 BPM에 대응하는 정수 lag를 탐색한다.
4. 120 BPM 중심의 약한 log-tempo prior로 후보를 선택하고, 주변 세 점의 포물선 보간으로 템포를 계산한다.
5. onset peak가 4개 미만이거나 자기상관 근거가 부족하면 결측으로 둔다.

여기서 55–200은 **후보 lag 탐색 범위**다. 원본 구현은 보간 후 출력에 이 범위를 다시 적용하지 않으므로, 이번 모듈도 최종 BPM을 임의로 자르거나 제외하지 않는다. 현재 15특성 추출기의 추가 범위 검사까지 가져오면 기존 S 입력 정의가 바뀐다.

부족도용 `librosa.beat.beat_track`의 템포를 이 필드로 사용하지 않는다.

### 4.2 `pulse_clarity`: 반복적인 박 구조의 대리 지표

```text
onset = librosa.onset.onset_strength(y, sr=22050, hop_length=512)
v = onset - mean(onset, float64)
R = autocorrelation(v)
pulse_clarity = clip(max(R[11:87]) / R[0], -1, 1)
```

librosa **0.11.0**의 기존 기본 onset 설정을 유지한다. lag 11–86은 약 0.25–2초 지연에 대응하며 끝점을 포함한다. 분모가 너무 작거나 필요한 길이를 확보하지 못하면 결측이다. 원래 같은 함수에서 함께 구하던 HPSS 비율은 이 값 계산에 쓰이지 않으므로 이번 세 특성 추출에서는 계산하지 않는다.

| 비교 항목 | 기존 15특성 `beat_clarity` | 이번 S의 `pulse_clarity` |
|---|---|---|
| onset | 자체 구현 64 mel dB 양의 변화 | librosa 기본 onset |
| 자기상관 탐색 | lag 15–43 | lag 11–86 |
| 분석 구간 | 최대 30초 | 전체 길이 |
| 일정한 onset | 0으로 처리 | 유효 자기상관이 없으면 결측 |
| 값의 절단 | 별도 절단 없음 | 원본대로 [-1, 1] 절단 |

따라서 기존 열의 이름만 바꾸어 사용할 수 없다. 값이 크다고 해서 사람이 반드시 박을 정확히 맞춘다는 뜻도 아니다.

### 4.3 `onbeat_support_deficit`: 검출 박의 상대적 강세 지원 부족

1. librosa 0.11.0에서 mel 64개로 구한 스펙트로그램을 dB로 바꾸고, 부족도용 onset을 만든다.
2. 원래 8박 탐색 코드에서 사용한 박 추적 방식으로 박 후보를 구한다.
3. 마지막 박 표시를 제외한 각 박에서, 다음 박까지 간격의 약 ±8% 범위 onset 최댓값을 읽는다.
4. 첫 박부터 마지막 박까지의 onset 95백분위수로 정규화한다.
5. 각 정규화 강세를 [0, 1]로 제한한 뒤 부족분을 평균한다.

```text
u_i = beat_peak_onset_i / track_onset_p95
onbeat_support_deficit = mean(1 - clip(u_i, 0, 1))
```

수치 범위는 0–1이며 클수록 **검출 박 후보의 상대적 강세가 약한 방향**이다. 0.244가 박의 24.4%가 없다는 뜻은 아니다. 사람이 주석한 정박 누락, 마디 첫박, 실제 안무의 첫 카운트를 검출한 지표도 아니다.

원본의 박 추적은 일반 librosa 호출과 완전히 같지 않다. 기존 대체 함수 네 개의 동적 계획법·마지막 박 선택·역추적·박 끝 정리 방식을 보존했다. 호출 중 필요한 내부 함수를 일시적으로 교체하고 `finally`에서 복원한다. 모듈 내부 호출은 lock으로 보호하지만, **같은 프로세스의 다른 코드에서 librosa 박 추적을 동시에 실행하는 멀티스레드 사용은 피한다.** 제공 CLI는 순차 처리한다.

## 5. 30초 클립과 보류 조건

원래 고정 S는 과거 전체 길이 음원에 대한 품질 조건을 사용한다.

| 조건 | 결과 |
|---|---|
| 검출 박 표시가 97개 미만 | `grid_status=hold`, `fewer_than_97_beat_marks` |
| 박 간격의 중앙값 주변에 있는 비율이 0.85 미만 | `grid_status=hold`, `irregular_detected_grid` |
| 박 간격이 중앙값의 0.65배 미만 또는 1.55배 초과인 비율이 0.04 초과 | 같은 격자 보류 |
| 박이 5개 미만이거나 onset 95백분위수가 매우 작음 | 부족도 계산 보류 |
| 세 특성이 모두 유한값이고 `status=ok`, `grid_status=ok` | 기존 S 입력 조건 충족 |

97개 조건은 원래 8박 탐색에서 이어진 기술적 조건이다. 인간의 난이도 경계가 아니다. `status=ok`라도 `grid_status=hold` 또는 `tempo_bpm` 결측이면 라벨링 대상이 아니다.

**일반적인 30초 클립은 97개 박 표시를 확보하지 못할 수 있다.** 따라서 5,258곡의 30초 파일에 새 추출기를 적용했다고 해서 전부 초급/초급X로 분류할 수 있는 것은 아니다. 기존 S와 801곡 참조를 유지하려면 같은 정의의 전체 길이 음원을 사용한다. 30초 전용 규칙을 원하면 품질 조건과 참조 분포를 별도 버전으로 설계·검증해야 한다. 이번 작업에서는 그 변경을 하지 않는다.

## 6. 실행 방법

저장소 루트에서 별도 가상환경을 사용하는 예시다. FFmpeg 실행 파일이 PATH에 있어야 한다. 기존 RF·XGBoost 환경의 requirements는 변경하지 않는다.

```powershell
py -3.12 -m venv .venv-difficulty
.\.venv-difficulty\Scripts\Activate.ps1
python -m pip install -r 03_classification/difficulty_rules/requirements-extraction.txt
ffmpeg -version
```

`03_classification/difficulty_rules/local_only/audio_manifest.csv`에 음원 목록을 만든 다음 실행한다.

```powershell
python 03_classification/difficulty_rules/extract_features.py --manifest 03_classification/difficulty_rules/local_only/audio_manifest.csv --output 03_classification/difficulty_rules/local_only/difficulty_features_run01.csv --audit 03_classification/difficulty_rules/local_only/extraction_audit_run01.json
```

이미 있는 출력은 덮어쓰지 않는다. 재실행할 때 `run02`처럼 새 출력명을 사용한다.

| 종료 코드 | 의미 |
|---|---|
| 0 | 모든 입력 행이 기존 S 입력 조건을 충족함 |
| 2, 출력 CSV·감사 파일 있음 | 일부 곡의 특성 결측·격자 보류·파일 오류가 있어 상태 확인 필요 |
| 2, 입력 거절 메시지 | 중복 ID·이미 있는 출력·잘못된 manifest 등으로 실행 전에 중단 |

출력의 세 특성을 팀원 코드에서 `track_id`로 연결하고, 기존 1차 선별 조건과 고정 S 규칙을 적용한다. 1차는 두 회귀 예측이 모두 0.50 초과인지 확인하는 단계다. 그 예측을 이 추출기가 새로 실행하지는 않는다.

## 7. 검증 범위와 환경

이번 검증은 **원본 구현과 새 구현을 동일 합성 PCM에서 비교**하고, 전체 파일 디코딩·입력 오류·출력 보존·내부 함수 복원을 확인하는 구현 검증이다. 구체적인 실행 기록은 [VALIDATION.md](VALIDATION.md)에 기록한다.

현재 확인 환경은 Python 3.12.16 / Linux, NumPy 2.3.5, SciPy 1.17.0, librosa 0.11.0, numba 0.63.1, llvmlite 0.46.0, soundfile 0.13.1이다. 과거 원본 오디오 환경 기록은 NumPy 2.5.5, SciPy 1.18.1, librosa 0.11.0, numba 0.68.1이다. 두 환경을 동일하다고 표현하지 않는다.

이번에 기존 934곡 원음을 전수 재추출하지 않았으며, 과거 저장 특성과의 전곡 수치 일치·Windows 실행·사람 난이도 타당성·모델 예측 성능은 검증 범위에 포함하지 않는다. 1,200곡 중지 작업도 재개하지 않았다.

## 8. 원본 근거

| 항목 | 팀 제공 원본 코드 |
|---|---|
| 템포 | `team3_fma_rhythm_ablation.zip`의 `support/previous_extract.py` |
| pulse clarity | 같은 ZIP의 `extract_rhythm.py` |
| 부족도 | `onbeat_support_results.zip`의 `fma_support/extract.py` |
| 박 추적·격자 조건 | 같은 ZIP의 `rhythm_evidence/deps/eight_v2/run.py` |
| 기존 S | 이전 기준 공유본의 `CRITERIA.md`, `rule_config.json`, 고정 `reference_801.csv` |

원본 코드의 SHA-256과 구현에서 보존한 부분은 [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)에 기록한다. 원음과 원본 연구 ZIP, 곡별 추출 결과는 공개 저장소에 넣지 않는다.
