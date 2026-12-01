# 분해 실행 설정

- `astra_cases_v1.json`은 현재 Astra 모델과 요청 한도, 검색 조건을 정의한다. 실제 유료 실행에는 호출·비용 한도를 명시한다.
- `beam_baseline.wsl.json`은 공식 Beam의 원래 DFS·heur-out 기준 실험을 재현하는 설정이다. 현재 중력 조건의 GNN 비교 명령은 [실행 안내](../docs/ASTRA_CASES_V1.md)에 있다.
- `lab_motor_frame_jig.json`과 `lab_motor_rear_fasteners.json`은 연구실 모터의 고정·체결 입력 자료다.
- `astra_6_2_medium_evaluation.json`은 2026-12-01 비교 실험에 사용한 GPT-6.2 Astra medium 프로필이다. 단가는 당시 프로그램의 비용 추정에 사용한 값이다.
