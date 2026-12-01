# Astra 순위와 해결 사례를 쓰는 분해 실행기

## 시작

Windows 화면은 저장소의 [분해 플래너.cmd](<../분해 플래너.cmd>)를 더블클릭한다. 탐색기에서 STEP 파일을 이 실행 파일 위에 놓으면 해당 파일이 선택된다. 입력 미리보기에서는 부품 ID·CAD 이름과 현재 받침 조건에서 측정한 RedMax 초기 안정성을 확인한다. 미리보기 후 실행하면 당시 복사한 원본·배치를 사용해 분해 회차의 입력을 다시 준비한다. 미리보기를 생략하면 읽기부터 분해까지 한 번에 진행된다. UI의 탐색 시간은 CAD 준비, 초기 안정성 검사, 최종 자료 생성 시간을 제외한다. [처음 사용하기](../README.md#이-pc에서-바로-사용하기)

일반 실행 진입점은 `tools/run_sequence_native_experiment.py`다. Windows에서 기존 Python으로 실행하면 전용 WSL의 Python 3.8과 공식 ASAP로 연결한다. 새 프로필의 기본 모델은 `configs/astra_cases_v1.json`의 `gpt-6-astra`다. `--run`에 새 결과 폴더를 지정한다.

아래 PowerShell 명령은 F 작업본에서 실행한다. 각 실행에는 새 출력 폴더 이름을 쓴다. `--mode prepare`는 기하·이미지를 생성하고 초기 안정성을 측정한다. `--mode gnn`은 같은 CAD를 준비해 공식 GNN 비교 실행기에 전달하고 결과 순서와 지지 수를 `result.json`에 쓴다. `--mode fixture`는 명시한 시험 순위로 실제 RedMax까지 실행한다.

```powershell
Set-Location F:/disassembly_research/design_v1_20261122
$py = 'C:/dev/disassembly_codex_ready_v2/.venv-orchestrator/Scripts/python.exe'
& $py -B tools/run_sequence_native_experiment.py --mode fixture --input /opt/asap-research/ASAP/assets/beam_assembly/original --assembly official_beam --family beam --unit cm --base 6 --run evidence/my_beam --max-attempts 16 --max-path 96 --max-stability 64 --seconds 180
```

STEP/STP는 원본 CAD를 지정한다. OBJ 한 파일은 `o`로 구분된 부품들을 읽고, 부품별 OBJ 폴더는 파일 이름과 조립 좌표를 사용한다. 단위 표기가 없는 OBJ는 mm로 기록하며 `--unit`으로 재정의할 수 있다. 기존 ASAP `config.json`의 `final_state`도 읽는다. 서로 다른 파일의 원점이 모두 겹쳐 배치를 확인하기 어려우면 진단을 남긴다. 기존에 배치 정보가 따로 작성된 자료에는 아래 JSON도 쓸 수 있다. 행렬의 병진은 mm, RedMax 입력은 cm다.

```json
{"unit":"mm","parts":[{"part_id":"pin","geometry_id":"pin_shape","mesh":"pin.obj","cad_name":"Pin","mesh_coordinate_frame":"part_local","assembly_matrix_mm":[[1,0,0,10],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]}
```

위 한 행은 형식 예시다. 실행 조립품에는 두 개 이상의 부품이 필요하다. STEP에서는 XCAF 정의 하나를 여러 발생 인스턴스가 공유할 수 있다. 조립품 계층을 따라 배치를 누적하고 한 부품의 여러 솔리드를 함께 메시화한다. 면이 없는 참조는 `source/occurrences.json`에 별도 기록한다. OBJ의 원래 부품 ID와 ASAP에 필요한 숫자 ID의 대응은 `part_mapping.json`에 있다. 부피는 닫히고 일관되게 배향된 메시에서 산출한다. 확인할 수 없는 값은 null이다.

## 초기 자세에서의 안정성

모든 분해 모드에서 검사는 순서 제안보다 먼저 실행된다. RedMax가 원래 조립 배치와 공식 바닥면을 사용한다. 받침을 지정한 경우 그 부품만 고정하고, 생략하면 모든 부품이 자유롭게 움직인다. 추가 지지는 0개다. 공식 안정성 검사기가 먼저 자유 부품의 이웃 접촉을 확인한다. 바닥 접촉은 부품 사이의 이웃으로 세지 않는다. 이 조건을 통과하면 중력을 적용해 최대 1,000단계(약 1초)를 적분한다. 관측 중 원래 접촉을 잃거나 허용 변위를 넘으면 중간에 종료한다. 한계값은 새 실행의 `input/initial_stability.json`에 기록된다.

| 초기 판정 | 실행 시 동작 |
|---|---|
| 통과 | 현재 조건에서 1초 관측을 마쳤다. 분해 모드는 첫 후보 탐색으로 넘어간다. |
| 불안정 | 미리보기와 결과에 해당 부품과 검출 시각을 표시한다. 분해 모드는 원래 ASAP의 자세·지지 탐색을 진행한다. |
| 판정 보류 | 초기 검사 기본 실시간 예산은 105초이며 `--initial-stability-timeout 초`로 조정할 수 있다. 미리보기는 준비한 CAD와 보류 사유를 보여주고, 분해 모드는 유료 호출 전에 중단한다. |
| 검사 오류 | 엔진·입력 무결성·중력 설정 등에서 발생한 오류를 기록하고 중단한다. |

초기 검사는 제거 후 잔여 부품의 안정성 검사와 별도로 집계한다. 초기 검사에선 분해 점수나 복구 경험을 생성하지 않는다. 감지된 부품과 원인은 공식 검사기의 관측 범위에 한정된다. 직접 GNN 명령을 쓰면 새 GNN 결과 폴더에 같은 이름의 검사 기록이 남는다.

## 한 회차에서 일어나는 일

부품 순위의 첫 목표는 검증된 전체 분해다. 완주 가능성이 비슷하면 최대 추가 지지가 적은 경로, 이어서 누적 추가 지지가 적은 경로를 선호한다. 실제 자세·방향·지지는 공식 ASAP이 정한다. 마지막 두 부품은 공식 질량·베이스 규칙을 따른다.

순위 요청의 `state.last_transition.additional_support_count`는 직전 채택 제거의 실측값이다. `state.max_additional_support`와 `state.cumulative_additional_support`는 현재 분기의 채택 경로 기준이다. 시작 상태에서는 세 측정값이 없고, 무지지로 제거를 통과하면 수치 0이 된다. 고정 베이스와 빼는 부품은 제외한다. 기본 정책은 성공한 동안 기존 순서를 유지한다. 실패 후 교훈을 작성할 때는 각 채택 단계의 지지 수와 실패 당시 남아 있던 부품의 초기 CAD 근접 관계를 함께 보낸다. 분기 하나의 기록으로 다른 순서보다 지지가 줄었다고 단정할 수 없다.

기본 `--rank-policy on-failure`에서는 첫 응답의 전체 순위를 저장한다. 부품이 제거될 때마다 Python이 그 순서에서 현재 DFS가 시도할 수 있는 부품만 골라 물리검증을 계속한다. 해당 상태에서 목표 부품의 허용 탐색을 마치고 실패 관측이 생기면 아직 시도하지 않은 후보와 피드백·검색 지침으로 Astra에 다시 묻는다. 다른 부품을 뺀 뒤에는 이전에 실패한 부품도 다시 후보가 된다. 되돌아가면 해당 조상 상태의 순위로 돌아간다.

`--rank-policy every-state`는 성공 뒤에도 모델에 순위를 다시 묻는 기존 비교 조건이다. 결정 기록의 `source=retained_order`는 Python이 저장한 순서를 사용한 단계이며 `plan_state`와 `plan_response`로 실제 원본 응답을 찾을 수 있다. 두 방식 모두 마지막 두 부품은 ASAP 규칙으로 처리한다. 새 기본 모드의 순위 응답 시도는 1회이며, `--no-guidance-generation`을 쓰면 별도의 유료 교훈 작성 없이 해결 사건과 근거만 기록한다.

1. Python이 상세 메시에서 완성 위치의 크기·중심·부피와 삼각형 표면 간 거리를 계산한다. 초기 근접 허용값은 0.1 mm다. +Z 상면과 (+X,+Y,+Z) 대각선의 직교투영 PNG를 생성한다.
2. 첫 Responses 요청에는 정적 기하, 유효 후보, Python 상태, PNG 두 장이 들어간다. 후속 요청은 `previous_response_id`와 최신 상태·실패·짧은 지침을 쓴다. 계획 대화는 서버 저장을 사용한다. 지침 생성은 별도의 `store=false` 요청이다. 근접은 체결·지지력·원인의 증명이 아니다.
   재계획의 `failure.result`와 `failure.evidence`는 마지막 검사 단계에 대응한다. `failure.observed_search`는 그 목표·상태에서 시도한 모든 자세의 경로·안정성 판정 횟수, 실제 힘 방향, 안정성 검사에서 반환된 부품을 함께 담는다. 마지막 경로 검사에서는 끝 자세의 근접 부품을, 마지막 안정성 검사에서는 실제 추가 지지 수를 측정할 수 있을 때 포함한다. 경로 통과 0건과 안정성 검사 미실시를 구분한다. 대표 실패 이미지는 근거로 저장한다. 재계획 요청에는 현재 부품의 측정 관계가 텍스트로 들어간다.
3. 순위 응답의 요청 ID, 상태 ID, 전체 후보 순열, 인용 사례 ID를 검사한다. 원래 DFS가 순서에 따라 자세·단일 힘 방향·지지·안정성을 검사한다. 고정 베이스는 제거 후보에서 제외한다. 백트래킹 때 베이스 외 미시도 자식이 없는 프레임을 반환한다. 마지막 두 부품은 원래 질량·베이스 규칙으로 고르고 실제 검사를 수행한다.
4. 각 방향 검사와 지지 검사의 종료 행렬을 다음 reset 전에 복제한다. 한 부품에 허용된 자세·방향·지지 검사를 마치고도 실패한 경계에서 사건을 연다. 마지막 원시 실패와 일치하는 상태만 대표 장면이 된다. 대상이 사라진 안정성 장면에서 그 부품의 직전 위치는 카메라 중심에만 쓰인다. 소요 시간 초과·전송 오류·근거 누락을 충돌로 분류하지 않는다.
5. 같은 시작 노드에서 연속 채택된 경로로 원래 부품 제거가 통과하면 국소 해결이다. Astra가 실패·선행 전이·목표 제거를 인용하는 조건부 순위 지침을 만들면 경험과 함께 등록한다. 지침이 skip이거나 유효하지 않으면 원자료만 남는다. 근거 ID와 관측 연결을 검사하지만 자연어 문장의 과학적 인과성까지 자동 증명하지 않는다.
6. 검색은 같은 검사 단계·결과에서 관측된 역할을 맞춘다. 초기 CAD에서 목표 형상, 관련 부품 형상, 둘의 상대 배치를 비교해 최대 세 교훈을 제공한다. 적용 조건·시도 전략과 항목별 유사도가 재계획 입력에 들어가며 인용 여부는 별도로 기록한다.
7. 채택한 가지의 행렬에서 영상과 핵심 그림을 생성한다. 확인된 완주에는 잔여 베이스와 역순 조립 후보가 있다. 부분 결과에는 검증된 부분 체인만 있다. `robot_verified=false`다.

## 교훈의 저장과 검색

한 사례에는 실제로 일어난 일과 Astra가 거기서 도출한 제안이 함께 들어 있다. 두 기록은 같은 사례 ID, 실행 ID, 검사·시도 ID로 연결된다.

| 구분 | 보관하거나 전달하는 내용 |
|---|---|
| 객관적 실패 상황 | 허용 탐색이 실패한 단계·판정·대표 검사, 당시 남은 부품, 목표와 관측된 이웃의 초기 CAD 형상·상대 배치. 경로 종료 시 가까이 있던 부품과 안정성 검사기가 지목한 부품은 서로 다른 역할이다. |
| 검증된 복구 | 실패한 바로 그 상태에서 이어진 채택 제거 전체를 순서대로 보관한다. 각 제거의 시도 ID·부품·추가 지지 수와 원래 목표의 최종 경로·안정성 통과 검사까지 추적한다. |
| Astra의 교훈 | 등록 당시 응답의 `applies_when`, `strategy`, 순서가 있는 `evidence_refs`를 그대로 쓴다. 재계획 요청의 `astra_guidance`에 세 필드가 들어가고, 과거 측정과 제거 순서는 `past_observation`에 들어간다. |

1. **생성·등록.** 원래 목표를 같은 분기에서 해결하면 Astra가 `create` 또는 `skip`을 결정한다. 등록 시 실패·중간 제거·목표 제거의 인용, 연속된 채택 경로, 검사 파일과 해시를 확인한다. 원문 조건·전략은 각각 최대 700자다. 검증된 사실은 해당 분기에서 그 순서로 제거가 통과했다는 것이다. 다른 순서와의 인과관계와 새 제품에서의 효과는 별도로 검증해야 한다.
2. **검색.** 현재와 같은 실패 단계·판정·역할의 사례에서 관련 부품들을 일대일로 대응시킨다. 대상 형상, 이웃 형상, 초기 배치 유사도의 평균으로 정렬하고 동점이면 사례 ID순으로 최대 세 건을 고른다. 형상에는 주축별 퍼짐과 크기, 배치에는 중심 거리·표면 간격·크기 비·확인 가능한 축 정렬이 쓰인다. 적용 조건·전략·인용 목록이 모두 정확히 같을 때만 중복을 제거한다. 교훈의 문장이나 이미지는 점수 계산에 들어가지 않는다.
3. **재계획.** 각 사례의 출처와 유사도, 현재와 비교할 과거 관측, 작성자 원문을 한 묶음으로 보낸다. 모든 중간 제거가 순서대로 들어가며, 자세한 수치는 가까운 이웃과 인용된 제거를 중심으로 담는다. Astra는 현재 후보 중에서만 순위를 정한다. 과거 사례의 ID는 그 사례 안에서만 유효하고, 적용할 교훈이 없으면 빈 목록으로 응답할 수 있다. 후보의 실행 가능성은 ASAP/RedMax가 검사한다. 검색에는 모델 호출이 없다. 원문을 포함한 직렬화 요청은 전송 전에 기존 문맥·호출·비용 한도를 검사한다.
4. **버전·감사.** 기하 검색은 `initial-cad-part-relations/v1`, 전달은 `astra-verbatim-guidance/v2`다. 기존 `relational_lessons_v1.json`과 네이티브 `case.json`은 원 응답·근거와 대조해 읽고, 변환본은 `relational_lessons_v2.json`에 쓴다. 새 등록은 번들 안에 두 기록을 보관한다. `frozen_index.json`은 전달 형식과 사례별 내용까지 식별한다. 구형 동결 파일로 새 평가를 요청하면 오류가 난다. 원문·필수 근거가 빠지면 변환 기록에 사례와 제외 사유가 남고, 해시 불일치는 무결성 오류로 처리한다. 새로 등록한 사례는 다음 실행부터 검색된다.

### 메모리 OFF와 ON 비교 실행

아래는 기존 02523 회차와 같은 물리 설정을 사용하는 WSL Bash 명령이다. 연구용 사례 저장소가 있는 작업본에서 실행한다. `PAST_RUN`은 해당 제품의 보관 회차, `CAD`는 그 회차에서 사용한 부품별 OBJ 폴더다. `NEW_AUDIT`, `NEW_OFF`, `NEW_ON`에는 서로 다른 새 경로를 지정한다. `CALL_CAP`, `USD_CAP`은 두 회차 각각에 승인한 한도로 설정한다.

~~~bash
py=/opt/asap-research/envs/asap/bin/python
collection="$PWD/.cases/astra_20261122_clean"
"$py" -B tools/convert_relation_lessons.py --store "$collection/asap_gravity" \
  --output "$NEW_AUDIT" --replay-run "$PAST_RUN"

common=(--mode astra --input "$CAD" --assembled-obj --unit cm --assembly 02523
  --family official_asap_test --evaluation --no-guidance-generation
  --config configs/astra_6_2_medium_evaluation.json --store "$collection"
  --frozen-index "$NEW_AUDIT/replay_frozen_index.json"
  --rank-policy on-failure --rank-attempts 1 --seed 0
  --physics-backend redmax --stability-gravity asap --initial-stability-timeout 240
  --max-grippers 6 --max-poses 3 --max-attempts 128 --max-path 4096 --max-stability 4096
  --max-planning-parts 64 --seconds 2700 --proximity-mm 0.1
  --max-calls "$CALL_CAP" --max-usd "$USD_CAP")
"$py" -B tools/run_disassembly.py "${common[@]}" --memory-off --run "$NEW_OFF"
"$py" -B tools/run_disassembly.py "${common[@]}" --run "$NEW_ON"
~~~

첫 명령은 오프라인이며 평가 제품 계열과 확인되는 동일 CAD 출처를 제외한 `replay_frozen_index.json`을 만든다. 뒤의 두 명령은 각각 새 Astra 대화를 여는 유료 실험이다. 버전·CAD·베이스·seed·물리 및 외부 시간 한도를 맞춘다. ON에서 검색된 사례 ID와 모델이 적용했다고 응답한 ID를 따로 확인하고, 완주·검증된 제거 수·최대/누적 지지·비용을 비교한다. `retrieval.json`과 `api.jsonl`에는 실제로 어떤 교훈이 제공됐는지 대조할 기록이 있다.

## CAD 입력에서 확인하는 것

일반 실행에는 CAD 경로와 새 결과 폴더를 준다. 부품 이름, 좌표, 고정 베이스, 제품별 정답 순서는 선택 사항이다. 유료 Astra의 호출·비용 한도는 실행 전에 지정한다.

```powershell
& $py -B tools/run_sequence_native_experiment.py --mode gnn --input 'F:/models/assembly.step' --run 'F:/disassembly_research/my_runs/first'
```

STEP은 XCAF의 전체 발생 경로, 실제 배치와 단위를 읽는다. 같은 부품 정의를 여러 번 배치했다면 위치별로 다른 부품 ID를 준다. 한 발생 항목 안의 솔리드 개수와 형상별 위치·부피는 계층 기록에서 확인할 수 있다. 모델러가 모든 형상을 하나의 compound로 내보내 독립 부품을 구분할 근거가 부족하면 분해를 시작하기 전에 그 사실을 기록한다. 화면에 놓인 CAD가 독립 부품들의 결합 방식이나 체결 정보를 모두 제공하는 것은 아니다.

기본 탐색 입력 한도는 계획 부품 128개이며 `--max-planning-parts`로 정한다. 초과하면 먼저 읽은 원본 계층과 크기를 보존한다. 작은 실험용 모듈이 필요할 때 `--input-scope repeated-module`을 지정하면, 원본에서 둘 이상 반복되면서 한도에 들어오는 가장 큰 조립 노드의 첫 발생을 택한다. 부모 파일의 해시와 발생 경로를 함께 기록한다. 전체 원본과 모듈의 결과 폴더는 각각 새로 만든다.

- `input/source_provenance.json`에는 확보한 원본의 해시와 확인 가능한 출처가 들어간다. 원본 옆의 선택적 `<CAD 파일명>.provenance.json`은 파일 해시가 맞을 때 정해진 출처 필드만 사용한다.
- `input/source/census.json`에는 발견한 발생 항목과 솔리드 수, 선택한 범위와 규모 진단이 들어간다. STEP의 `input/source/hierarchy.json`에는 발생 경로별 배치와 정의가 있다.
- `input/part_mapping.json`, `geometry.json`, `surface_distances.json`, `top.png`, `oblique.png`는 준비된 입력의 ID, 실제 배치, 표면 관계, 초기 모습을 보여 준다. 독립 작업 단위를 정하지 못한 STEP도 별도 표시 예산 안에서 원본 모습을 그린다.
- `checks/`는 실제 검증기 판정, `execution_frames.json`은 영상 프레임과 검사 사이의 대응이다. 채택된 제거가 없으면 마지막 검사 장면이 영상에 들어갈 수 있다.
- `export_v1.json`은 검증된 연속 경로, 부품별 CAD 배치, 증거 파일 해시를 전달한다. 완주한 경우에만 `assembly_candidate`가 채워진다. 입력 단계에서 멈추면 `diagnostic.json`과 `result.json`에 원인을 기록한다.

## 기억과 실행 예산

회차 시작에 사례 ID·원본 해시를 `frozen_index.json`에 고정한다. 운영 라이브러리는 `.cases/astra_20261122_clean/asap_gravity/`이며, 첫 Astra 실행이 빈 DB를 만든다. 기본 실험에서는 `--store`를 생략해 같은 라이브러리에 이어서 저장한다. 같은 사건은 한 번만 등록한다. 테스트용 라이브러리는 별도 폴더와 DB의 도메인으로 구분한다.

평가에는 `--evaluation --family 제품계열 --exclude-family 다른평가계열`을 사용한다. 평가용 신규 지침은 운영 인덱스에 들어가지 않는다. 같은 수집분과 운영·시험 구분으로 v2에서 사전 고정한 모집단은 `--frozen-index`로 지정한다. 초기화 이전 목록이나 DB를 지정하면 출처 불일치로 중단된다. paired OFF는 `--memory-off`를 더한다. 새 대화와 동일한 물리·시간 예산을 사용해야 한다.

`--max-calls`와 `--max-usd`는 순위·교정·지침을 합친 회차 상한이다. 준비와 도움말에는 키가 필요 없다. 유료 모드에는 양수 상한이 필요하다. 네트워크 자동 재전송은 없으며 출력 계약 교정은 기본적으로 최초 포함 두 시도까지다. 오류 후 독립 대화나 휴리스틱으로 계속하지 않는다. 토큰·예약·실제 응답 사용량을 분리한다. 금액은 설정 단가로 계산한 프로그램 추정치다.

전체 탐색은 기본 180초이며 `--seconds 600`처럼 지정할 수 있다. 완주 여부를 우선할 때 `--no-time-limit`을 주면 전체 경과 시간으로 끊지 않는다. 한 후보의 원래 RedMax 검사, 후보·경로·안정성 횟수와 유료 호출·비용 상한은 계속 적용된다. 전체 시간 제한이 없더라도 모든 허용 후보가 실패하거나 다른 상한에 도달하면 부분 결과로 종료한다.

## 파일을 확인하는 방법

| 확인 목적 | 회차 폴더 안의 파일 |
|---|---|
| 최초 입력·원본 배치 | `input/geometry.json`, `input/part_mapping.json`, `input/surface_distances.json`, `input/top.png`, `input/oblique.png` |
| 코드·입력·조건의 재현 | `settings.json`, `code_versions.json`, `physics.json`, `native_input.json` |
| 실제 요청·조건별 실패와 수락 | `api.jsonl`, `events.jsonl`, `attempts.json`, `checks/` |
| 문제 장면·선택적 이미지 특징·동결 목록·지침 인용 | `incidents.json`, `checks/*_target.png`, `checks/*_embedding.npy`, `frozen_index.json`, `retrieval.json` |
| 결과·영상·조립 전달 | `result.json`, `media.json`, `execution.mp4`, `execution_frames.json`, `export_v1.json` |

최종 영상은 실제 실행에서 표본화한 월드 행렬을 다시 그린 것이다. 단계 사이에는 장면 전환이 있다. 동적 프레임이 없는 검사에는 실제 정지 장면만 남긴다. F의 입력 파일과 해시가 같은 바이트만 Linux RAM에 잠시 올려 RedMax가 자체 SDF를 만들게 한다. 영구 파일은 F에 기록한다.

```powershell
& $py -B tools/check_disassembly_export.py evidence/beam_delivery/export_v1.json --zip evidence/another_beam_export.zip
```

전달 도구는 압축된 파일을 직접 읽어 해시를 다시 계산한다. `export_v1.json`과 같은 폴더에 기록된 원본 좌표, 부품 메시와 거리표, 분기별 검사·대표 실패 이미지·영상 프레임까지 패키지에 포함한다. 연구실 데이터가 들어 있는 패키지는 F에 보관한다.

## 이 장비에서 사용한 의존성

공식 ASAP commit `3727e716b57e0b508c4e9ecd9fefa6953e8f72da`, WSL `ASAP-Ubuntu`, ASAP Python 3.8.0, 별도 STEP helper Python 3.10.12를 사용했다. 로컬 `.runtime/`의 OpenCascade 휠은 `cadquery-ocp-novtk 7.9.3.1.1`이다. DINOv2 모델 revision은 `ed25f3a31f01632728cabb09d1542f84ab7b0056`이고 safetensors SHA-256은 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`이다. 사용한 Transformers는 4.39.3, Torch는 1.13.1+cpu다. 기존 연구 환경의 패키지는 교체하지 않았다. 의존성이 빠진 새 작업본에서만 아래를 사용한다.

```bash
/usr/bin/python3 -B tools/setup_design_assets.py ocp
/opt/asap-research/envs/asap/bin/python -B tools/setup_design_assets.py vision
```


## 잔여 부품의 중력 설정

Astra와 공식 GNN은 기본값 `--stability-gravity asap`에서 원래 ASAP의 중력 있는 안정성 장면을 그대로 사용한다. RedMax의 cm-g 좌표에서 값은 (0, 0, −9.8) cm/s²다. `--stability-gravity earth`는 이전 지구 중력 조건(−980.665 cm/s²)을 재현한다. CAD의 단위 변환과 방향별 제거 경로의 외력은 종전 설정을 따른다.

모델에 첫 순위를 요청하기 전에 실제 RedMax를 열어 `gravity_preflight.json`에 측정값을 기록한다. 각 잔여 안정성 장면도 첫 계산 전에 실제 값을 대조해 `stability_gravity.jsonl`에 기록한다. 값이 다르면 그 실행은 오류로 끝난다. 중력 검사가 통과해도 해당 물체가 안정하다고 판정한 것은 아니다.

기본 RedMax 사례는 `asap_gravity/`, 지구 중력 사례는 `earth_gravity/`에 저장한다. 고정한 사례 목록도 중력 조건이 맞아야 읽을 수 있다. GNN은 기본 실행기의 `--mode gnn`으로 호출한다. 준비된 입력에는 `python -B tools/run_asap_gnn.py --prepared-input PREPARED/input --gnn-weights WEIGHTS.pt --run NEW_RUN --base 0 --budget 16 --seconds 180`를 쓸 수 있다. 예시의 0은 실험에서 정한 고정 부품 ID다. `tools/run_asap_earth.py`는 과거 지구 중력 실험 재현용 진입점이다.
