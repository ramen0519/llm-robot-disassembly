# 결정과 미확인 사항

## 2026-12-01 · 관측으로 검색하고 작성자 교훈을 전달

- 같은 유형의 실패와 초기 CAD 관계가 검색 순위를 정한다. Astra 조건·전략·인용은 저장과 전송 사이에 다시 쓰지 않는다. 서로 다른 원문은 별도 후보로 유지한다.
- 연속된 복구의 물리 근거와 그 복구에서 얻은 조건부 조언을 구분한다. 비교 실험에서는 같은 모델·프롬프트·물리 설정과 동일한 v2 동결 모집단을 사용한다. 지지 수나 완주율에 미치는 효과는 새 대응 실험에서 확인해야 한다.

## 2026-12-01 · 공개 실행 조건

검증기는 공식 ASAP/RedMax를 사용한다. Astra는 제거 시도 순위를 제안한다. 회차 시작 시 동결한 사례만 검색하고 새 평가 사례는 같은 평가 입력에서 제외한다.

## 2026-11-22 · 새 연구는 빈 기억에서 시작

현재 실험의 초기 장기 기억은 0건이다. 과거 카드·교훈·스킬 및 모의 시험 사례는 재현용 보관본에 둔다. 새 실험에서 이전 자료를 자동 이관하거나 첫 요청에 넣지 않는다. 같은 수집분에서 새로 등록된 해결 사건만 다음 실행의 동결 목록에 들어간다.

## 2026-11-22 · 과거 지식의 용도

11월 19일 동결본과 등록 Python 스킬은 이전 방식의 비교·재현 자산으로 보존한다. 현재 기본 실행은 별도 사례 저장소를 사용한다. 과거 자료를 이미지 검색 사례로 옮길 때에는 실패 관측과 같은 시작 노드에서 이어진 원래 목표 제거 근거, 실제 실패 이미지의 출처를 확인하고 현재 등록 절차를 적용한다. 원문만 가져와 운영 사례로 세지 않는다.

## 2026-11-22 · 분해 설계 v1

- 순위는 Astra, 상태·검증·되돌림은 Python과 공식 ASAP이 관리한다. 최종 두 부품의 native 규칙도 기록한다.
- 후보의 허용 자세 전체 실패와 개별 검사를 구분한다. 원래 목표가 같은 시작 노드에서 이어진 채택 경로로 제거돼야 장기 저장 자격을 얻는다.
- 조회할 기억은 실행 시작에 고정한다. 실패 검사 단계와 결과가 같은 사례에서 실제 PNG의 DINOv2 임베딩으로 최대 3건을 찾는다. 모의 응답 사례는 분리된 DB를 사용한다.
- 기본 단위는 시뮬레이터 cm로 통일하고 입력 단위·변환을 남긴다. 지지·물리 기준은 upstream과 동일하게 적용했다. 수치 기하만으로 제작 의도나 체결 상태를 추론하지 않는다.
- 추후 확인할 것은 자유로운 실제 Astra의 해결지침 생성·인용·재사용과 미지 제품에서의 유용성이다. [근거와 실행 예산](../reports/MASTER_DESIGN_DELIVERY_20261122.md)

## Publication decisions and open questions — 2026-11-21

The user explicitly requested pushing the current work to ramen0519/llm-robot-disassembly for other people to inspect.

A broad snapshot including the full experience library and historical documents was rejected by automatic approval review because the publication inventory/privacy review was insufficient. No files were uploaded by that attempt. The scope was reduced to an exact reviewed source allowlist; the full 704-card library and historical conversation/context documents are excluded.

Open: portable configuration for C-only guards and Windows/WSL launchers; independent physics validation of the battery input/contact assumptions; frozen-knowledge ablations; robot implementation.

Do not silently relax the verifier or rewrite the planner as part of publication. Future physics-policy changes need separate conditions and records.
