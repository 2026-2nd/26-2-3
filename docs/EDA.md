# 공개 브랜치 자료 안내

이 브랜치의 초기 공개 범위는 코드 및 방법론 문서입니다. 아래 기존 문서가 언급하는 CSV, PNG, JSON/JSONL, 원본 음원 및 감사 로그는 공개 가능 범위 확인 전까지 이 브랜치에 포함하지 않습니다. 데이터가 없는 상태에서 전체 재현 및 검증 명령을 바로 실행할 수 없습니다. `docs/UPLOAD_SCOPE.md`를 먼저 확인하세요.

---

# FMA 데이터 구축 및 EDA

이 작업은 기존 연구 산출물(`fma_modeling.zip`, `FMA_LineDance_Project.zip`)에서 데이터 및 특성 추출 부분을 분리해 GitHub에 통합하기 위한 것이다. 기존 모델링 결과를 새로 생성하거나 변경하지 않았다.

## 데이터와 분석 조건
- FMA Medium 5,258곡, 아티스트 1,622명. 타깃은 Echo Nest Danceability이며 실제 라인댄스 난이도의 정답이 아니다.
- 기존 13개 음향 특성에 타격성 에너지 비율 및 박자 선명도를 추가한 15개 특성 데이터도 포함한다. 공통 트랙과 라벨 및 기존 수치가 동일하다.
- 아티스트 단위 고정 분할: Train 3,678곡(1,093명), Validation 797곡(264명), Test 783곡(265명). 아티스트 교집합 없음.
- 기존 BPM 결측 142곡, beat_regularity 결측 152곡. 학습 시 train 중앙값을 사용하고 validation/test는 이 값으로 대치한다.
- 신규 추천 후보 498곡의 특성은 학습 표본과 분리되어 있으며 후보 선정과 특성 감사에 대한 기록만 포함한다. 추천 결과나 모델은 본 브랜치의 범위 밖이다.

## 주요 파일
- `data/original/data/README_ko.md`: 13개 특성 정의, 원천, 수집일, 라이선스, 기존 처리 조건.
- `data/original/data/modeling_dataset.csv`, `splits.csv`, `track_metadata.csv`: 기존 데이터, 분할, 추적 정보.
- `data/original/data/pipeline/`: 원천 확보, 추출, 전처리, 검사, train EDA 코드.
- `data/original/data/train_profile.png`, `train_profile.json`: 기존 train-only EDA.
- `data/processed/modeling_dataset_15.csv`: 확장 데이터.
- `docs/features.md`, `docs/audio_acquisition.md`, `src/`: 확장 특성 정의 및 재현 절차.
- `data/external/fma_*`, `logs/audio_acquisition.jsonl`, `data/processed/*audit*`: 데이터 출처 및 추출 감사 기록.

## 실행 방법
원본 실행 환경: Python 3.12.14. 저장소 루트에서 실행한다. 이미 추출된 CSV의 검증에는 MP3가 필요 없다.

```bash
python -m pip install -r requirements.txt
python data/original/data/pipeline/validate_dataset.py data/original/data
python src/audit_audio_features.py --require-complete
```

두 번째 감사 스크립트는 감사 결과와 일부 CSV/JSON을 다시 쓰므로, 기존 결과 파일의 해시를 그대로 보존하려면 별도 복사본에서 실행한다. 학습용 EDA 그림을 다시 생성할 때에는 아래 명령을 실행한다(기존 그림과 JSON 덮어쓰기).

```bash
python data/original/data/pipeline/profile_train.py data/original/data
```

원본 음원부터 재현할 때에는 FFmpeg, curl이 필요하다. `docs/audio_acquisition.md` 및 `data/original/data/README_ko.md`에 있는 명령을 따른다. 외부 데이터 파일이 필요하고 네트워크 및 디코더 환경에 따라 차이가 발생할 수 있다.

## 이번 통합 전 확인
2026-11-30, 원본 데이터 검증 스크립트 및 확장 특성 감사 스크립트를 별도 복사본에서 정상 실행했다. 5,258곡/13개 기존 특성과 15개 확장 특성, 동일 트랙·기존 값, 기존 PCM 해시 및 신규 후보의 분리 조건을 확인했다. 원본 MP3 재다운로드·재추출, 모델 재학습은 이번 통합 작업에서 수행하지 않았다.

## 출처 및 라이선스
FMA 공식 저장소: https://github.com/mdeff/fma (Defferrard et al., ISMIR 2017). 메타데이터는 원본 안내에 따라 CC BY 4.0이며, 음원은 곡별 라이선스를 따른다. 원본 수집일, 라이선스 문구/URL 및 데이터 해시는 원래 데이터 README 및 감사 파일을 참조한다. 이 패키지에는 원본 음악 파일이나 외부 Spotify 데이터셋, 상업 음악 MP3를 포함하지 않는다. 공개 저장소에 올리기 전 팀에서 원천 및 파생 데이터 재배포 조건을 최종 확인한다.

## PR 검토 항목 (팀원이 직접 결정)
- 데이터 출처 및 공개 가능 범위 확인
- 공통 분할, 13/15개 특성 연결 및 실행 방법 확인
- 검증 결과와 기존 연구 방향의 일치 여부 확인
- 병합/보류 및 실제 판단 사유는 팀원이 PR에서 직접 작성
