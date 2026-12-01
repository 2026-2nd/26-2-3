# 설치 및 실행 안내

## Windows + VSCode

기존 FMA 실험은 Python 3.12.14 환경에서 수행되었다. Windows 안내는 실행 준비 절차이며 전체 재현을 보장하지 않는다. Anaconda는 필요하지 않다.

```powershell
git clone https://github.com/2026-2nd/26-2-3.git
cd 26-2-3
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python --version
ffmpeg -version
ffprobe -version
curl.exe --version
```

FFmpeg/ffprobe 및 curl은 원본 음원부터 처리하는 경로에 필요하다. 패키지 설치가 실패하면 임의로 버전을 바꾸기 전에 환경과 오류를 기록한다. 루트 requirements.txt는 원본 FMA 통합 실험의 기존 버전을 보존한다.

## 현재 가능한 범위

코드 및 방법론 확인이 가능하다. 공개되지 않은 데이터는 기존 팀 내부 원본에서 적법하게 확보하고 docs/EDA.md 및 docs/UPLOAD_SCOPE.md의 위치에 배치한다. 필요한 파일이 없으면 전체 검증 명령을 실행 완료로 기록하지 않는다.

입력이 준비된 복사본에서 기존 EDA 검증 절차:

```powershell
python data/original/data/pipeline/validate_dataset.py data/original/data
python src/audit_audio_features.py --require-complete
```

감사 스크립트가 일부 결과를 다시 쓰므로 원본 보존을 위해 별도 복사본에서 실행한다.

## 후속 작업

FMA 회귀 결과 확인과 원본 입력을 사용하는 재실행 방법은 [FMA_MODELING.md](FMA_MODELING.md)를 참조한다. 외부 참조·추천 실행은 아래 안내를 따르며 Sprint 실험 명령은 후속 반영한다. 특히 Sprint는 experiments/linedance/를 독립 실행 루트로 유지한다. 원본/변형 음원, 대용량 모델 및 제한된 입력은 팀 내 허용된 위치에서 공급한다.

GitHub 인증은 개인 환경에서 관리하며 토큰을 코드·노트북·커밋에 포함하지 않는다.

## 외부 참조 및 추천 분석

[참조 연구 및 재검증 안내](LINEDANCE_REFERENCE.md)의 원본 입력 경로 및 명령을 사용한다. 공개 집계표만 확인하려면 notebooks/03_linedance_reference/summary.ipynb를 실행한다. 원본 다운로드 없이 결과를 읽으며, 재분석 시에는 원본과 분리한 복사본을 사용한다.

VSCode에서 공개 요약 노트북을 실행할 경우 별도의 Jupyter Python 커널이 필요하다. 예: `python -m pip install ipykernel` 후 VSCode Jupyter 확장에서 프로젝트의 .venv를 커널로 선택한다. 이 추가 안내는 기존 FMA 학습 requirements와 실험 설정을 변경하지 않는다.
