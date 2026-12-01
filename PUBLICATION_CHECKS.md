# 공개본과 후속 구현 검증

## 2026-12-01 · 교훈 원문 전달 v2의 검증 범위

공개 소스에는 변환기·요청 대조 도구와 합성 회귀 사례를 포함한다. 로컬 운영 자료에서 이전 사례 31건과 02523의 보관 재계획 3회를 오프라인으로 확인했다. 전송 직전 요청은 로컬 대역에서 받아 원 응답과 대조했다. 연구용 사례 원문, 요청 로그, CAD, 이미지와 동결 인덱스는 운영 저장소에서 관리한다.

[구현 상태와 테스트 수](IMPLEMENTATION_STATUS.md) · [실행 및 재현 방법](docs/ASTRA_CASES_V1.md#메모리-off와-on-비교-실행)

## 2026-12-01 · 현재 플래너 공개 검증

공개 브랜치는 `research/astra-cases-v1`이다. 실행·도구·검증기의 Python, C, 셸 소스 43개가 연구 작업본과 바이트 단위로 일치했다. 공식 ASAP 서브모듈은 `3727e716b57e0b508c4e9ecd9fefa6953e8f72da`에 고정돼 있다. 평가에 사용한 [GPT-6.2 Astra medium 설정](configs/astra_6_2_medium_evaluation.json)도 실험에 기록된 SHA-256과 대조했다.

- Python 소스 64개를 구문 검사했다. WSL에서 CAD 입력·초기 안정성 계약·실패 후 재계획·관계 교훈·Astra 계약 등 70개, Windows에서 작업 실행·타이머·미리보기 19개 검사가 통과했다. 과거 02275 요청 원장이 필요한 검사 3개는 건너뛰었다. 검사는 외부 통신을 막고 실행했다.
- [합성 예제 준비 스크립트](examples/desktop_demo/prepare_demo.py)로 받침판·블록·핀의 STEP과 실제 입력 렌더러의 768 × 768 상면·대각선 PNG를 만들었다. 두 PNG는 기존 합성 예제 미리보기와 SHA-256이 일치했다.
- 공개 커밋의 추가·수정 파일 형식과 내용을 점검했다. 실험용 CAD, 원시 API 로그, 사례 DB, 학습 교훈 원문, 모델 가중치와 생성된 실행 자료는 로컬에서 관리한다. 기존 공개 스냅샷의 검증·목록은 당시 커밋에 관한 기록이다.

검사에 사용한 모듈은 `test_relation_lessons`, `test_failure_ranking`, `test_stability_gravity`, `test_astra_cases_v1`, `test_astra_prefix`, `test_final_cad_intake.CommonCadInput`, `test_initial_stability.InitialContracts`, `test_live_physics.LivePhysics`, `test_desktop_job`, `test_desktop_timer`, `test_desktop_preview`다. 이번 배포 검증에서 새 유료 Astra 호출은 0회다.

## 2026-11-22 후속 로컬 브랜치

F 드라이브에서 공개 기준 커밋 `034006a`으로부터 독립 작업본을 만들었다. 보존 점검에서 C 작업본과 일치하는 공개 파일 577개를 대조했다. 실험 산출물·연구실 CAD·로컬 모델과 키는 Git에 포함하지 않는다. 이 후속 브랜치는 로컬에만 있다.

[실측, 모의 응답과 미실행 항목](reports/MASTER_DESIGN_DELIVERY_20261122.md) · [산출물 무결성 검사](evidence/release_verification.json)

## Publication verification — 2026-11-21

The user requested publication to `https://github.com/ramen0519/llm-robot-disassembly`.

## Passed

- Exact reviewed copy of 577 existing files; original and copied SHA-256 values match. Source files were rechecked after preparation.
- Existing Python files: 533 AST syntax checks passed. This does not imply runtime/physics success.
- Two generated skill sources match their registered SHA-256 values; no regeneration or new registration.
- Portable tests: 39 passed with Python site-packages disabled (`-B -S`); no model, CAD or physics execution. [Log](reports/publication/portable_tests.txt).
- Secret/privacy scan: no genuine API token, private key, personal user path, email or phone found. The `sk-proj-fake...` literal in the redaction test is a deliberate fake and was reviewed.
- Original C-drive code/results unchanged. All publication files/test temporary files were written on F. E was not accessed.

## Failed / limited

A broader test command ran 59 tests: 49 passed, 10 errors. Those errors are C-only ledger/memory path restrictions on this F-drive checkout. They were not bypassed. [Full log](reports/publication/extended_tests_known_path_errors.txt).

The portable 39 tests are a subset/recheck, not an additional 39 independent successful tests. No fresh installation, complete test suite, live API or full RedMax run was performed for this publication.

## Actual offline commands

```text
python -B -m unittest tests.test_relational_knowledge tests.test_relational_retrieval tests.test_relational_migration tests.test_relational_runtime tests.test_scored_order_skill -v
# 59 tests, 10 path-guard errors

python -B -S -m unittest tests.test_relational_knowledge tests.test_relational_retrieval tests.test_relational_migration tests.test_scored_order_skill.ScoredOrderSkillTests.test_id_independent_numeric_program_and_complete_ties tests.test_scored_order_skill.ScoredOrderSkillTests.test_no_io_no_part_ids_no_shapes_leak -v
# 39 tests, OK
```

The existing orchestrator Python executable was used, with all temporary storage directed to the F-drive publication directory. No package was installed.

## Distribution scope

The full experience library, private CAD, original attachments, credentials, raw provider requests/responses, build products and large trajectories are not included. See PUBLICATION_MANIFEST.json for the exact existing files. New explanatory documents and example source extracts are identified by the initial Git commit.

The repository commit records the submitted snapshot. Remote upload verification is recorded separately in the local publication receipt after push.
