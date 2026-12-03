# 고정 이진 기준

[CRITERIA.md](CRITERIA.md)와 [rule_config.json](rule_config.json)은 이전에 공유한 S 기준을 보존한다. 고정 참조표는 팀 내부에서 별도로 공급하고 `local_only/reference_801.csv`에 둔다. 추출 및 S 계산·이진 판정 실행 코드는 [상위 모듈](../README.md)을 따른다. 기준 JSON은 이전 버전의 바이트를 그대로 유지하며, 새 실행기는 파일 해시를 검증한다. [실행 연결 안내](../docs/SCORING.md)를 참고한다.
