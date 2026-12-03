> 주의: 이 문서의 전곡 S/801곡 관련 기술은 이전 실험의 이력입니다. **새로운 30초 라벨의 기준은 `docs/CLIP30_MIGRATION.md`와 `README.md`를 우선합니다.**

# CNN 스펙트로그램 추출 방법

구현: [`spectrograms.py`](../spectrograms.py), [`extract_spectrograms.py`](../extract_spectrograms.py). 설정: [`config.json`](../config.json).

## 1. 무엇을 이미지로 표현하는가

음원의 파형을 짧은 시간 구간으로 나누고, 각 구간의 주파수별 에너지를 계산한다. 이를 128개의 mel 대역으로 묶고 dB로 변환하면 시간 × 주파수 배열이 된다. 세로 방향은 mel 주파수, 가로 방향은 시간, 색은 해당 위치의 에너지다.

CNN에는 **축·글자·색상표를 그리기 전 수치 배열**을 넣는다. 코드가 저장하는 `.npy`는 `float32` 배열이며, 검토용 PNG는 같은 배열을 사람이 보기 좋게 표현한 파일이다. PNG의 색상·제목·파일명에서 라벨을 학습하는 구조가 아니다.

기존 15개 음향 특성은 곡을 요약한 숫자들이다. 그 표만으로 원래 스펙트로그램을 복원할 수 없으므로 **같은 곡의 실제 음원**이 필요하다.

저장소의 [실제 FMA 예시 그림](../figures/fma_train_logmel_examples.png)은 기존 Train의 CC0 곡 `20090`, `115761`에서 추출했다. 공식 FMA Medium에서 확보한 두 음원의 PCM 해시가 기존 EDA 기록과 모두 일치했다. 이는 초급 O/X 라벨 또는 모델 예측을 표시한 그림이 아닌 실제 추출 예시다. [출처·해시 기록](example_sources.json)

## 2. 분석 구간과 디코딩

| 항목 | 고정 방식 |
| --- | --- |
| 오디오 스트림 | FFmpeg가 읽는 첫 번째 오디오 스트림 |
| 채널·샘플링 | 모노, 22,050 Hz, little-endian float32 PCM |
| `fma_clip` | FMA Medium의 이미 만들어진 클립 시작부터 최대 30초 |
| `full_track` | `start=max(0, floor(duration/2)-15)`초에서 최대 30초 |
| 최소 길이 | 디코딩 결과 25초 이상 |
| 25초 이상 30초 미만 | 오른쪽에 0을 채워 총 661,500 샘플로 고정 |
| 음량 처리 | 곡별 최대 진폭 정규화나 loudness 정규화 없음 |
| 품질 확인 | 유한한 모노 PCM, 평균 파워 10^-9 이상 |

FMA Medium 자체가 원곡에서 만들어진 30초 클립이므로 그 파일에 중앙 구간 절단을 다시 적용하지 않는다. 외부 전곡은 중앙 30초를 선택한다. 메타데이터 길이·코덱·프리뷰 시작점 차이까지 자동으로 같아진다는 의미는 아니다. 각 행에 실제 선택 시작점, 디코딩 샘플 수, 패딩 샘플 수를 남긴다.

`source_sha256`은 입력 음원 파일 전체 바이트, `pcm_sha256`은 **선택한 구간의 패딩 전 모노 float32 PCM**을 대상으로 한다. 전체 음원 S 추출기의 PCM 해시와 30초 CNN 구간의 PCM 해시는 서로 다른 대상일 수 있다.

### S 라벨과 CNN 입력: 같은 30초 FMA 클립

이번 버전에서는 `clip30_three_features_v1`로 추출한 30초 음향 특성 3개와 **고정 Train 참조 782곡**으로 계산한 `beginner_binary_clip30_v1`을 사용한다. 같은 track_id의 FMA Medium 30초 클립에서 CNN 입력 log-mel을 만든다. 입력 PCM SHA-256을 EDA 메타데이터와 대조한다.

라벨 임계값 `S <= 39.89769820971866`, 참조 해시 `d07a21dd019b3b8373108fea2ac2c0b3282ff9d7c8d3cf83946ce7bafca8d6c7`; 최소 17개의 검출 박 지점과 원래 세 음향 특성 산식은 변경하지 않는다. 보류 2곡에는 라벨을 대입하지 않는다. 진호님 RF/XGBoost의 1차 선별 결과를 CNN 라벨에 사용하지 않는다.

참고: 라벨은 연구팀이 설계한 음향 규칙의 **대리 정답**이지, 사람 기준으로 검증된 안무 난이도 정답이 아니다. 이전 전체 음원 S 801곡 기반 라벨 및 과거 CNN 정확도는 이번 버전의 결과로 인용하지 않는다.

## 3. STFT와 mel 파워

| 설정 | 값 |
| --- | ---: |
| `sample_rate` | 22,050 Hz |
| `n_fft`, `win_length` | 2,048 samples |
| `hop_length` | 512 samples |
| 창 함수 | periodic Hann |
| `center` | `False` |
| 파워 | 복소 STFT 절댓값의 제곱 (`power=2`) |
| `n_mels` | 128 |
| `fmin`, `fmax` | 0 Hz, 11,025 Hz |
| mel 척도 | `htk=False` |
| mel 필터 정규화 | `norm="slaney"` |

periodic Hann 창은 길이 N=2,048에 대해 `w[n]=0.5-0.5*cos(2πn/N)`다. 창을 곱한 구간에 STFT를 적용한 뒤 파워를 구한다.

```text
Z = STFT(waveform, n_fft=2048, hop_length=512, window="hann", center=False)
P = abs(Z) ** 2
M = mel_filterbank @ P
```

샘플 수 661,500, 중심 패딩 없음일 때 시간 프레임 수는 다음과 같다.

```text
1 + floor((661500 - 2048) / 512) = 1288
```

따라서 저장 배열 shape는 **`(128, 1288)`**, 배치와 채널을 붙인 모델 입력은 **`(batch, 1, 128, 1288)`**이다. FFT 창은 약 92.88 ms, 이동 간격은 약 23.22 ms다. 프레임 뒤쪽에서 완전한 창을 만들지 못하는 잔여 샘플은 STFT에 포함되지 않는다.

이 CNN의 128 mel·Slaney 필터는 기존 EDA 특성 추출기의 64 mel·HTK 필터와 다르다. 기존 음향 특성을 재정의하는 변경이 아니라, 동일 곡의 음원으로 만드는 **별도의 CNN 입력 표현**이다.

## 4. dB 변환

```python
librosa.power_to_db(mel_power, ref=1, amin=1e-10, top_db=80)
```

기본 변환은 `10*log10(max(M, 1e-10))`이며, 해당 곡 배열의 최대 dB보다 80 dB 이상 낮은 값을 하한으로 자른다. `ref=1`은 고정된 수치 기준이다. 이는 음압을 보정해 측정한 실제 dB SPL이 아니다. 또한 곡의 최대값을 0 dB로 옮기는 `ref=np.max` 방식과 다르다.

결과는 연속적인 `float32` 값으로 저장한다. 픽셀을 8-bit RGB로 바꾸거나 그림 크기를 늘이거나 줄인 뒤 학습하지 않는다.

## 5. Train에서만 정규화

원래 log-mel 배열은 곡별로 따로 표준화하지 않는다. 학습 시 **Train 곡의 시간 프레임 전체만** 사용하여 mel 대역별 평균과 모집단 표준편차를 계산한다.

```text
x_normalized[mel,time] = (x[mel,time] - train_mean[mel]) / train_std[mel]
```

표준편차가 10^-6보다 작은 상수 대역은 분모를 1로 둔다. 계산한 평균·표준편차는 checkpoint에 저장하고 Validation, Test, 외부 곡에도 그대로 적용한다. Validation/Test 값으로 정규화 값을 다시 맞추지 않는다. 원본 PNG와 정규화된 모델 입력은 동일한 시간·주파수 구조를 공유하지만 수치의 스케일은 다르다.

## 6. CNN에 들어간 뒤의 형태

| 단계 | 출력 shape (배치 제외) |
| --- | --- |
| 정규화된 log-mel | `1 × 128 × 1288` |
| Conv 16 stride 2, ReLU, MaxPool 2 | `16 × 32 × 322` |
| Conv 32 stride 1, ReLU, MaxPool 2 | `32 × 16 × 161` |
| Conv 64 stride 1, ReLU, MaxPool 2 | `64 × 8 × 80` |
| 전역 평균 풀링 | `64` |
| Linear | logit `1`개 |
| sigmoid | `P(초급 O)` |

파라미터 수는 23,361개이며 구조 ID는 `BeginnerCNN_16_32_64_s2`다. 실제 FMA 학습 전에 CPU 메모리·계산량을 고려하여 첫 Conv의 stride를 2로 정했다. 이전 stride 1 구현의 합성 검증 결과는 별도 구현 기록으로 보존하고 최종 구조의 검증과 구분한다. 스펙트로그램의 원래 `128 × 1288` 배열은 유지되며, Conv 내부에서 공간 크기를 줄인다. 실제 춤 동작이나 안무 영상을 입력하는 모델은 아니다.

## 7. 그림·추출 기록·공개 범위

추출기는 같은 수치 배열의 검토용 PNG를 만들 수 있다. 원음 해시, 구간, 패딩, 설정 해시, `.npy` 해시, 실제 FFmpeg/Python/패키지 환경을 추출 기록에 남긴다. 원본 또는 설정이 바뀐 캐시는 같은 입력으로 간주하지 않는다.

실제 음원의 스펙트로그램을 공개할 때는 원음의 출처와 이용 조건 및 파생 그림의 공개 범위를 확인한다. 그 전에는 `local_only/`에서 검토한다. 공개된 합성 예시는 **추출 방식 설명용 합성 신호**임을 제목·캡션에 표시한다. 합성 예시의 차이를 실제 초급/초급X 곡의 차이나 FMA 실험 결과로 해석하지 않는다.

참고 API: [librosa STFT](https://librosa.org/doc/0.11.0/generated/librosa.stft.html), [mel filter](https://librosa.org/doc/0.11.0/generated/librosa.filters.mel.html), [power_to_db](https://librosa.org/doc/0.11.0/generated/librosa.power_to_db.html). 정확한 프로젝트 재현 조건은 위 고정 설정과 보존된 코드가 우선한다.
