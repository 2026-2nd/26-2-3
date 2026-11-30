# 공개 브랜치 자료 안내

이 브랜치의 초기 공개 범위는 코드 및 방법론 문서입니다. 아래 기존 문서가 언급하는 CSV, PNG, JSON/JSONL, 원본 음원 및 감사 로그는 공개 가능 범위 확인 전까지 이 브랜치에 포함하지 않습니다. 데이터가 없는 상태에서 전체 재현 및 검증 명령을 바로 실행할 수 없습니다. `docs/UPLOAD_SCOPE.md`를 먼저 확인하세요.

---

# 15개 음향 특성의 정의와 재현 조건

## 공통 신호 처리

기존 ZIP에 포함된 `data/pipeline/extract_features.py`를 수정하지 않고 재사용한다.
`src/extract_features_15.py`는 해당 모듈을 불러와 기존 13개를 계산하고, 두 개를 추가한다.
기존 5,258곡의 학습용 CSV에는 제공받은 13개 값을 그대로 유지하고, 재확보한 동일 ID 음원에서
계산한 두 열을 연결한다. 재추출한 13개와 PCM SHA-256의 대조 결과는
`data/processed/feature_extraction_summary.json`에 기록한다.

FFmpeg의 첫 번째 오디오 스트림을 mono, 22,050 Hz, little-endian float32 PCM으로 변환한다.
처음부터 최대 30초를 사용하며 25초 미만, 비유한 PCM, 평균 프레임 파워가 10^-9 미만인
거의 무음 파일을 제외한다. 곡별 최대 진폭 정규화나 음량 정규화를 적용하지 않는다.
FMA Medium은 원곡에서 잘라낸 30초 클립이므로 원곡의 처음 30초라는 뜻은 아니다.

FMA의 [공식 생성 코드 `creation.py`](https://github.com/mdeff/fma/blob/master/creation.py)의
`trim_audio`는 메타데이터의 원곡 길이 D초가 30보다 크면 시작점을
`D // 2 - 15`초로 잡아 중앙 30초를 FFmpeg `-ss start -t 30 -acodec copy`로 추출한다.
30초 이하인 음원은 복사한다. 따라서 외부의 **전곡**을 확보했다면 같은 중앙 구간 선택을
먼저 적용한 뒤 이 특성 추출기로 처리하는 것이 원곡 첫 부분을 쓰는 것보다 조건에 가깝다.
메타데이터 길이 오차, 코덱 프레임 단위 잘림, 이미 만들어진 상업 프리뷰의 시작점까지
완전히 일치시킨다는 뜻은 아니다. 기존 FMA 클립에 중앙 잘림을 다시 적용하지 않는다.

프레임 길이 N=2,048, hop L=512, periodic Hann 창을 사용한다. 프레임 중심 패딩은 하지 않는다.
마지막에 완전한 프레임을 구성하지 못하는 샘플은 프레임 통계에서 제외한다. 프레임률은
f_r=22,050/512=43.06640625 Hz이다. 실수 FFT의 비음수 주파수 bin은 1,025개이다.

프레임 t의 창 적용 전 파형을 x_t[n], 창을 w[n]이라 하면

\[
Z_{t,k}=\operatorname{rFFT}_k\{x_t[n]w[n]\},\qquad Q_{t,k}=|Z_{t,k}|^2.
\]

기존 특성의 파워 통계는 제공 코드와 동일하게 단측 스펙트럼 Q를 사용한다.
총 파워가 10^-12보다 큰 프레임을 유효 스펙트럼 프레임으로 취급한다.
멜 필터는 0 Hz부터 Nyquist까지 HTK 변환 m(f)=2595 log10(1+f/700)에서 등간격의
66개 경계점을 두어 만든 64개 삼각형 필터이며 면적 정규화는 없다.
멜 파워의 dB 값은 B[t,m]=10 log10(max(sum_k Q[t,k]M[m,k],10^-12))이다.

## 기존 13개 특성

| 열 | 정의와 단위 |
|---|---|
| tempo_bpm | 아래 onset envelope의 평균을 제거한 자기상관의 국소 최댓값을 55–200 BPM 구간에서 탐색한다. 120 BPM 중심의 약한 log2 prior를 적용하고 정점 보간 후 BPM을 계산한다. 자기상관 비율 <0.08 또는 유효 onset <4개면 결측이다. 보간값이 55–200 밖이면 BPM과 beat_regularity를 함께 결측 처리한다. |
| beat_regularity | 선택된 주기 주변의 onset을 동적 계획법으로 연결한 박자 간격의 1/(1+표준편차/평균). 유효 간격이 4개 미만이면 결측이다. |
| onset_density | prominence=max(0.5×onset 표준편차,10^-7), 최소 거리 round(0.12 f_r) 프레임으로 검출한 onset 수 / 디코딩된 길이(초). |
| onset_strength_mean | o[0]=0, o[t]=(1/64) sum_m max(B[t,m]-B[t-1,m],0)의 전체 프레임 평균. |
| rms_mean | 창 적용 전 프레임별 sqrt(mean_n x_t[n]^2)의 시간 평균. |
| rms_std | 같은 프레임 RMS의 모집단 표준편차(ddof=0). |
| low_band_power_ratio | 유효 프레임에서 20–200 Hz에 해당하는 Q의 합 / 모든 주파수 Q의 합. |
| spectral_centroid_mean | Q로 가중한 프레임별 평균 주파수의 시간 평균(Hz). |
| spectral_bandwidth_mean | Q로 가중한 프레임별 중심 주파수 주변 표준편차의 시간 평균(Hz). |
| spectral_rolloff_mean | 누적 Q가 프레임 총 파워의 85%에 최초 도달하는 주파수의 시간 평균(Hz). |
| zero_crossing_rate_mean | 창 적용 전 프레임의 인접 샘플 부호가 바뀌는 수 / (N-1)의 시간 평균. |
| spectral_flatness_mean | 유효 프레임의 max(Q,10^-12) 기하평균 / Q 산술평균의 시간 평균. |
| mfcc2_mean | 멜 dB에 orthonormal DCT-II를 적용한 두 번째 계수(index 1)의 유효 프레임 평균. |

상세 tie-break, peak interpolation, dynamic programming은 보존된 원본 코드가 최종 명세이다.
BPM 결측은 0이나 추정 중앙값을 실제 측정값으로 표시하지 않는다.

## 신규 특성 1 타격성 성분 에너지 비율

열 이름은 `percussive_energy_ratio`이다. HPSS는 실제 악기 분류가 아니라 스펙트럼의
시간 방향 지속성과 주파수 방향 확산을 이용한 성분 분리이다. 이를 타악기 수나 실제 드럼의
비중으로 해석하지 않는다.

진폭 스펙트럼 A=|Z|에 길이 31의 중앙값 필터를 적용한다. H는 시간 축 필터,
P는 주파수 축 필터이다. 경계 처리는 SciPy `ndimage.median_filter`의 `mode="reflect"`이다.
시간 필터 폭은 약 0.72초, 주파수 필터 폭은 약 334 Hz에 대응한다.

\[
\widetilde H_{t,k}=\operatorname{median}_{i=-15}^{15} A_{t+i,k},\qquad
\widetilde P_{t,k}=\operatorname{median}_{j=-15}^{15} A_{t,k+j}.
\]

\[
M^H_{t,k}=\frac{\widetilde H_{t,k}^2}{\widetilde H_{t,k}^2+\widetilde P_{t,k}^2},\qquad
M^P_{t,k}=1-M^H_{t,k}.
\]

분모가 0인 bin에서는 두 mask를 각각 0.5로 둔다. 이 경우 해당 bin의 원 신호 파워가
0이면 에너지 기여도도 0이다. 분리 복소 스펙트럼은 Z^H=M^H Z, Z^P=M^P Z이다.
본 실험은 역변환한 waveform 대신 **분리 스펙트럼의 에너지 비율**을 사용한다.
DC 및 Nyquist의 가중치 c_k=1, 나머지 단측 FFT bin의 c_k=2로 두어 실수 FFT의
양측 에너지에 대응시킨다.

\[
E_H=\sum_{t,k}c_k|Z^H_{t,k}|^2,\quad
E_P=\sum_{t,k}c_k|Z^P_{t,k}|^2,\quad
\text{percussive\_energy\_ratio}=\frac{E_P}{E_H+E_P}.
\]

범위는 [0,1]이다. 두 mask가 에너지를 선형 보존하는 것은 아니므로 분모를 원곡의
에너지로 바꾸지 않는다. 프레임 중첩과 경계 때문에 역변환 waveform 에너지 비율과
완전히 같은 값이라고 주장하지 않는다. 모든 데이터에서 이 정의를 고정한다.

방법 출처: Derry FitzGerald (2010), *Harmonic/Percussive Separation Using Median Filtering*,
DAFx-10. [원 논문](https://dafx10.iem.at/papers/DerryFitzGerald_DAFx10_P15.pdf).
HPSS soft mask/중앙값 필터의 구현 관례는
[librosa 공식 HPSS 문서](https://librosa.org/doc/main/api/generated/librosa.decompose.hpss.html)를 참고했다.
이 실행은 librosa 의존성을 사용하지 않으며 위에 명시한 SciPy 구현을 사용한다.

## 신규 특성 2 박자 선명도

열 이름은 `beat_clarity`이다. 기존 onset_strength_mean과 **동일한** o[t]를 사용한다.
구간 내 평균을 제거한 v[t]=o[t]-mean(o)에 대해 양의 지연 자기상관을 계산한다.

\[
R(\ell)=\sum_{t=0}^{T-1-\ell}v[t]v[t+\ell],\qquad
\rho(\ell)=R(\ell)/R(0).
\]

60–180 BPM에 대응하는 정수 lag 집합은

\[
\mathcal L=\{\lceil60 f_r/180\rceil,\ldots,\lfloor60 f_r/60\rfloor\}
=\{15,\ldots,43\}.
\]

\[
\text{beat\_clarity}=\max_{\ell\in\mathcal L}\rho(\ell).
\]

R(0)≤10^-12인 상수 envelope는 주기 증거가 없으므로 0으로 정의한다. 각 lag별 유효
샘플 수 T-lag로 추가 보정하지 않는다. 전역 R(0) 정규화이며, 각 lag에서 독립적으로
계산한 Pearson 상관계수와 다르다. 수학적 범위는 [-1,1]이고 관측값을 임의로 [0,1]로
절단하지 않는다. 최대값 탐색에 tempo prior나 양수 peak 선별을 적용하지 않는다.
정수 lag이므로 정확한 60/180 BPM 경계와 약간 다르며 탐색 끝점에서의 실제 주파수는
약 60.09–172.27 BPM이다. 180 BPM에 가장 가까운 14 lag(184.57 BPM)은 범위를 벗어나 제외된다.

이는 **반복적인 onset 구조의 선명도**를 나타내는 대리 지표이다. BPM 추정값의 정확도,
안무의 쉬움, 실제 사용자의 춤 선호도 또는 음악의 우수성을 측정하지 않는다.

## 비교 원칙 및 라이선스

모든 특성 조건은 동일한 track_id 집합과 기존 아티스트 단위 분할을 사용한다.
음원 확보에 실패하면 신규 두 특성이 있는 곡만으로 A13/B15/C14를 다시 비교해야 한다.
원본13 전체 표본과 신규15 일부 표본을 직접적인 성능 개선 비교로 사용하지 않는다.
특성 추출에는 라벨, 분할, 아티스트명, 장르, 인기도를 사용하지 않는다.

FMA 공식 원천은 [mdeff/fma](https://github.com/mdeff/fma)이다.
메타데이터는 CC BY 4.0, 음원은 곡별 라이선스를 따른다.
곡별 원문 라이선스, URL, 수집 시각, ZIP 멤버, MP3 해시는 `data/external/fma_*`와
`logs/audio_acquisition.jsonl`에 저장한다. 다운로드한 MP3는 결과 패키지에 재배포하지 않는다.
