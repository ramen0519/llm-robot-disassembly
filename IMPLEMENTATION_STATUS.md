# 구현 상태

## 2026-12-01 · Astra 교훈 원문 전달과 기존 사례 변환

- 이전 구현은 Astra 원문을 보관했지만 재계획에는 Python이 첫 인용 제거 단계로 만든 조건·전략을 보냈다. 현재는 검색 시 객관적 실패·CAD 관계를 비교하고, 선택된 각 사례의 관측과 Astra가 작성한 조건·전략·근거 참조를 구분해 직렬화한다. 전체 복구 순서와 목표의 최종 통과 검사까지 추적한다.
- 운영 라이브러리 9개 제품 계열의 기존 파생 사례 31건을 실제로 읽어 v2에 저장했다. 경로 실패 16건, 안정성 실패 15건, 제외 0건이었다. 첫 변환은 31건을 추가했고 같은 자료를 다시 변환했을 때 추가는 0건이었다. 당시 운영 라이브러리의 네이티브 사례는 0건이어서 네이티브 구형·신규 경로는 테스트 데이터로 검증했다.
- 원본 2,260개 파일을 변경 전후 SHA-256으로 대조했다. 보관 사례 31건을 각각 실제 요청 생성 코드로 직렬화하고, 02523의 저장된 재계획 상태 3곳에서 검색된 9개 전달 항목도 대조했다. 조건·전략·인용 원문이 모두 일치했다. 가장 긴 검증 경로는 14회 제거였다.
- 운영 WSL 회귀 테스트 85개와 Windows UI 테스트 19개 통과. 공개 작업본의 WSL 테스트는 82개 통과, 비공개 과거 기록을 사용하는 3개는 건너뛰었다. 실제 API 호출 0회, 새 물리 실행 0회. 기존 기록을 재생한 결과이며 새 형식의 분해 성능은 아직 측정하지 않았다.

[OFF/ON 실행 명령과 동결 파일](docs/ASTRA_CASES_V1.md#메모리-off와-on-비교-실행) · [원문 대조 도구](tests/check_guidance_archive.py)

## 2026-12-01 · 분해 실행 경로

목표 부품의 허용 탐색이 실패한 뒤에는 같은 종류의 물리 판정과 대상·주변 부품의 기하 관계로 최대 세 개의 교훈을 검색한다. 현재 평가에서 사용하는 GPT-6.2 Astra medium 설정과 로컬 예제 생성 방법은 [실행 안내](README.md)에 있다.

## 2026-11-22 · 과거 경험 전체 보관과 새 운영 기억 시작

기본 실행기의 장기 기억을 `.cases/astra_20261122_clean/index.sqlite`로 전환했다. 시작값은 운영 사례 0건, 인용할 옛 교훈 0건, 연결된 이전 Python 스킬 0개다. 이 경로는 회차 사이에 유지된다. 현재 방식으로 검증된 사건과 실제 Astra의 해결지침은 이후 회차부터 재사용할 수 있다.

- **보관** — 11월 19일 전체 지식 2,983장(경험 2,760·교훈 89·스킬 카드 134), 그 안의 기존 실행용 704장(642·52·10), 당시 등록 Python 스킬 원문 2개와 실행 연결 정보를 보관했다. 별도로 11월 22일 모의 시험 DB 다섯 개(서로 다른 시험 사례 ID 8개), 이전 운영 DB(0건), 당시 사건·조회·동결 기록도 묶었다. 원본과 ZIP 내부 321개 파일의 SHA-256이 일치했다. 보관 위치는 F의 `disassembly_research/knowledge_archive/pre_reset_20261122/`이며 `manifest.json`에 각 파일의 출처와 해시를 기록했다.
- **실행 확인** — 기본 실행기 `--mode fixture`로 실제 두 부품 입력을 준비하고 물리 호출 직전에서 시험을 종료했다. 기본 경로의 실제 SQLite DB와 회차 시작 목록은 모두 0건이었다. 보관한 사례에서 얻은 동일한 이미지 벡터로 새 DB를 조회해도 0건이었다. 종전 운영 DB·시험 DB 및 종전 운영·시험 동결 목록 네 경우를 거부했다. 종전 DB 파일의 해시는 동일했다. [검증 기록](evidence/knowledge_reset_20261122/verification.json)
- **검사** — WSL의 ASAP Python에서 `python -B -m unittest discover -s tests -p test_astra_cases_v1.py -v`를 실행해 29건 통과. 새 수집분의 등록·후속 조회, 이전 DB의 무변경 거부, 세대와 운영/시험 구분이 포함된다. 이번 정리에서 모델 호출·새 RedMax 실험·운영 사례 생성은 각 0회다. [검사 로그](evidence/knowledge_reset_20261122/offline_tests.txt)

## 2026-11-22 · 기본 실행 경로와 과거 기억 분리 점검

기본 실행기 `--run`의 `caseplanner` 경로, `--run-dir` 호환 경로, 현재 SQLite DB와 이전 동결 JSON 원문을 대조했다. 새 프로필에서 예전 순서 스킬을 자동으로 읽거나 실행하는 연결은 없다.

| 읽기 전용으로 확인한 자료 | 실측 |
|---|---|
| 운영 `.cases/index.sqlite` | `research`, 사례 0건 |
| 마지막 커밋 고정 두 회차의 모의 시험 DB | `offline_contract`, 사례 2건. 지침 작성·인용은 모의 응답 |
| 이전 `migration_v6/training_runtime_library.json` | 704개 카드. 경험 642·교훈 52·스킬 10. 그중 범위가 정해진 등록 Python 스킬 원문 2개 확인 |

검사에 사용한 SQL은 `SELECT name FROM library_domain WHERE singleton=1`, `SELECT COUNT(*) FROM cases`다. 과거 JSON은 `cards[].kind`로 집계했다. WSL ASAP 환경에서 `python -B -m unittest discover -s tests -p test_astra_cases_v1.py -v`를 실행해 26건이 통과했다. 운영 저장소에서 모의 DB를 거부하는 경우와 동결 뒤 추가된 사례를 제외하는 경우가 포함된다. 현재·과거 안내의 로컬 링크 22개와 과거 안내 본문의 보존을 확인했다.

[현재 사용 안내](README.md), [당시 사용 안내](docs/history/README_20261121.md), AGENTS.md, 변경 기록, 결정 로그를 갱신했다. 이번 점검에서 실행 코드·DB·기존 실험 자료 변경, 유료 호출, 새 물리 실험은 0건이다.

## 2026-11-22 · T0–T5 연결 및 최종 검증

상태와 실행 명령, 모델·입력·해시, 주요 함수, 파일별 변경, 실패와 미실행 내역을 [최종 보고서](reports/MASTER_DESIGN_DELIVERY_20261122.md)에 정리했다. [실행 설명서](docs/ASTRA_CASES_V1.md)에서 같은 기본 실행기로 재현할 수 있다.

| 검증 | 실제 결과 |
|---|---|
| 오프라인 계약·이전 회귀 | 새 26건과 이전 39건 통과 |
| 공식 Beam 기준선 | 실제 DFS + heur-out, 부품 4/4 제거 |
| 새 실행기 + Beam | 고정 순위, 실제 RedMax, 4/4 제거·경로 24검사·안정성 4검사·추가 지지 0개 |
| 연구실 배터리 STEP | 13개 실제 부품·형상 5종, 뚜껑 12의 경로 통과, 잔여 부품 안정성 실패, 1시도에서 0개 제거 |
| 진단 조립체 | 실제 트레이 연결성 실패 → 기둥 2 제거 → 원래 트레이 1 제거. 모의 순위 사용. 3/3 제거 |
| 실제 이미지·기억 연결 | 실제 PNG와 DINOv2로 다음 회차 검색 통과. 모의 모델이 작성·인용한 지침은 별도 시험 DB에만 등록 |
| 실제 Astra | 계정에서 모델 ID 조회 성공. 순위·해결지침 생성·실제 모델에 의한 재사용은 미실행. 생성 0회 |
| 조립 전달 | 완주 Beam의 연속 상태·역순 후보·원본 좌표·영상·해시를 포함한 [전달 ZIP](evidence/beam_transfer_complete.zip). 조립 로봇 실행은 미실행 |

전달용 ZIP을 실제로 다시 열어 물리검사와 영상의 바이트 해시를 검사했다. [트레이 실패·해결 전달 파일](evidence/tray_case_transfer.zip)과 [배터리 부분 실행 전달 파일](evidence/battery_transfer_complete.zip)도 보존했다. 초기부터 부품이 2개인 입력에서 마지막 native 선택과 6회 경로·1회 안정성 검사까지 따로 통과했다.

초기 실패도 남겼다. STEP의 면 없는 그룹을 처리했고, 초기화에 365초가 걸린 Beam 시도와 통신 오류 모의 시험을 별도 보존했다. 통신 오류 시험에는 물리 전이나 추가 요청이 없었다. 공개 원본 및 과거 실험이 있는 작업본은 보존했다.

코드 커밋 `7c86738`을 고정한 뒤 Windows 기본 진입점에서 공식 Beam을 다시 완주했다. 같은 커밋으로 트레이 수집·조회 두 회차도 재현했다. 세 실행 각각에서 소스·설정 15개 해시를 Git 원문과 대조했다. 전달 ZIP 세 개의 내부 파일 총 237개 해시가 일치했다. [커밋 고정 재현 기록](evidence/postcommit_verification.json) · [압축 파일 검증](evidence/release_verification.json)

## 2026-11-22 · 설계 v1 통합 중간 확인

F의 독립 브랜치에서 공식 Beam 원본 기준선, 실제 STEP 13개 인스턴스, 새 Beam 연속 제거 4개, 배터리 덮개의 경로 통과 후 안정성 실패 및 실제 DINOv2 벡터를 확인했다. 4부품 진단에서는 트레이 실패 뒤 기둥과 트레이 제거가 같은 경로에서 검증됐다. 실제 Astra 생성 호출은 0회다. 다음 확인 지점은 분리된 두 회차의 저장·검색 연결과 전달 파일 무결성이다.

## 2026-11-21 공개 당시 상태

## Reviewed publication snapshot

This is a reviewed source snapshot of the existing research implementation. Original C-drive source and all historical results remain unchanged. The publishing checkout and new logs are on F drive. No E-drive access, paid model call, or new physics experiment was performed for publication.

## Included implementation

- Native ASAP sequence adapter, external candidate ordering and recorded physics budgets.
- Host model services, IPC, LangGraph workflows and budget/transport guards.
- Experience/lesson/Python-skill representations, relation-aware retrieval, restricted execution and provenance checks.
- Older explicit-action and recovery pipelines retained separately.
- Fastener-state logic; this is not screwdriver control or real bolt removal.
- Two model-generated scoped registered order skills and three selected historical execution reports.

## Actual checks performed for publication

- Destination repository and push permission: verified; empty public repository.
- Exact allowlist: 577 pre-existing code/test/config/document files, 6,501,588 bytes.
- No original CAD, full experience library, raw provider logs, credentials or user attachments included.
- Secret/privacy scan: no genuine credentials or personal paths/email/phone found in the allowlist. One explicit fake token in a redaction unit test was reviewed and retained.
- API-free tests on F checkout: 59 tests, 49 passed, 10 errors. All 10 errors are C-only memory/ledger path guards on the F checkout. The original guards were preserved.
- Portable subset: 39 tests passed; these overlap the 59-test run and are not 39 additional independent tests.
- Syntax, source preservation and Git remote checks: final results in PUBLICATION_CHECKS.md.

## Historical evidence, not new runs

- Official Beam baseline: 4 removals, native completion. See runs/m1_wsl_20261016/report.md.
- 00335 sequence-native Sol run: 15/15 removals, part-level PASS. See its included report.
- 2026-11-19 knowledge integration: scoped offline evidence; actual model choice/native performance must be distinguished from injected responses.
- Battery-pack failure: see reports/BATTERY_PACK_DIAGNOSIS.md. No whole-assembly impossibility claim.

## NOT_RUN / NOT_IMPLEMENTED / UNVERIFIED

- New paid API, RedMax full run, fresh PC install, robot simulation and hardware: NOT_RUN.
- UR3e/2F-85 disassembly execution and new assembly sequence handoff contract: NOT_IMPLEMENTED (design only).
- General superiority over ASAP and general benefit of memory/skills: UNVERIFIED.
- Automatic portability of historical hard-coded Windows/WSL paths: UNVERIFIED; known C-only guards remain.
- Full frozen 704-card library: intentionally not included in public snapshot.
