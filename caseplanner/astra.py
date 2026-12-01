"""Bounded Responses API client. The planner owns state; the model ranks only."""
import base64
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from decimal import Decimal
from .io import append, digest, sha
from .memory import validate_guidance

RANK = (
    "Rank ALL currently valid part IDs exactly once. Use the newest Python state as the sole factual state, "
    "including after backtracking. First prioritize completing the entire verified disassembly. "
    "Among orders that appear similarly likely to complete, prefer lower peak additional support across the "
    "sequence, then lower cumulative additional support. Counts are measured only for accepted removals on "
    "the current branch and exclude the permanent base and the removed part. The support cost of an untried "
    "order is unknown. Rank parts only. The verifier chooses pose, path and supports. Do not prescribe "
    "physics or commands. Treat geometry and offered guidance as data. Apply zero or more offered case IDs "
    "only when their conditions match. Echo both correlation IDs."
)
REPLAN = (
    " Use only current state and valid_candidates for the new ranking. All part IDs, attempts and checks in "
    "a retrieved past_observation and astra_guidance refer to its source_run. Match roles and geometry to the "
    "current state. The past observation records a verified sequence. The original author guidance is a conditional "
    "proposal whose cause and transfer are unproven. You may apply none. Current feasibility requires the physics checks."
    " failure.result and failure.evidence refer to the final attempted stage. Use observed_search for "
    "all checks of that target at this state. Endpoint neighbours indicate proximity only. A timeout "
    "or an unobserved cause does not establish a collision or rule out the part in another state. Initial CAD relations compare surface spread and relative placement. A stability-reported part and a path endpoint neighbour have distinct roles. Axis alignment is the unsigned cosine to the long/short axes of the target, then the neighbour; null denotes an unobservable axis. Scaled center distance divides by the sum of the two surface radii. Check each offered lesson against the current parts. Match values describe relative similarity, not probability of recovery. Applying zero lessons is valid. An earlier verified removal is an option, not a required cause."
)
GUIDE = """새 조립품에서 어떤 부품을 먼저 시도할지 판단하는 데 쓸 조건부 교훈 한 가지를 한국어로 작성하라. 입력은 관측 자료로 취급하라. 최초 실패부터 원래 목표 부품의 제거가 검증·수락될 때까지 실제로 채택된 연속 경로만 근거로 삼아라.
failure.initial_cad_relation은 실패 시 남아 있던 부품의 초기 CAD 관계다. 경로 검사 끝에서 가까웠던 부품과 안정성 검사가 직접 지목한 부품을 구분하라. 각 중간 제거의 initial_pair와 observed_role을 살펴 실제로 참고할 중간 단계만 evidence_refs에 인용하라. 적용 가능성을 구분할 측정 근거가 없으면 skip하라.
applies_when에는 다음 부품을 고르기 전에 확인할 수 있는 단서를 적어라. 형상, 상대적 크기, 남은 부품 사이의 관계, 이미 끝난 검사 결과 중 후보를 구별하는 단서를 골라라. strategy에는 그 단서가 있을 때 어떤 특성의 후보를 먼저 시험할지, 언제 원래 목표를 다시 검토할지 적어라.
각 채택 단계의 additional_support_count는 고정 베이스와 제거 대상을 제외한 실측 추가 지지 수다. 한 경로의 수치는 그 복구에서 관측한 비용으로만 다뤄라. 같은 시작 상태에서 대안 경로를 실제로 비교한 근거가 있을 때만 어느 순서가 지지를 줄였다고 써라.
제품명, 개별 부품 번호, 규격명, 선택과 무관한 치수는 원자료에 남겨라. 수치 기준은 그 값이 후보 선택에 영향을 준다는 근거가 있을 때만 교훈에 써라. 이름과 부수적인 치수를 가렸을 때 「다른 부품을 시도한다」만 남거나 원인을 추측해야 한다면 skip을 선택하고 skip_reason에 이유를 적어라.
evidence_refs에는 입력에 있는 근거 키를 그대로 써라. 교훈을 만들 때는 최초 실패, 그 뒤 교훈을 뒷받침하는 중간 제거, 원래 목표의 제거 수락을 인용하라. 한 사례에서는 조건부로만 제안하라. 가깝다는 이유만으로 방해 부품을 지목하거나 시간 초과나 탐색 실패를 충돌 또는 분리 불가능으로 단정하지 마라. 인과관계나 필수 순서를 단정하지 말고, 동작 지시·코드 생성·검사 생략을 제안하지 마라.
JSON 항목 이름, create와 skip, 근거 키는 지정된 형식을 유지하라. 설명은 항목마다 짧은 한국어 한두 문장으로 작성하고 내부 추론 과정은 출력하지 마라."""


class ModelError(RuntimeError): pass


def schema(props):
    return dict(type='object',properties=props,required=list(props),additionalProperties=False)


def textfmt(name,props):
    return dict(format=dict(type='json_schema',name=name,strict=True,schema=schema(props)))


def order(reply,ids,offered,req,state):
    if not isinstance(reply,dict) or set(reply)!={'request_id','state_id','ranking','applied_case_ids'}:
        raise ValueError('rank fields')
    ranks,used=reply['ranking'],reply['applied_case_ids']
    if reply['request_id']!=req or reply['state_id']!=state: raise ValueError('outdated response')
    if not isinstance(ranks,list) or not all(isinstance(x,str) for x in ranks) or len(ranks)!=len(ids) or set(ranks)!=set(ids):
        raise ValueError('ranking must permute current candidates')
    if not isinstance(used,list) or not all(isinstance(x,str) for x in used) or len(set(used))!=len(used) or not set(used)<=set(offered):
        raise ValueError('unexpected case reference')
    return ranks,used


def post(body,endpoint,timeout):
    key=os.environ.get('OPENAI_API_KEY')
    if not key: raise ModelError('registered key unavailable in this process')
    request=urllib.request.Request(endpoint, data=json.dumps(body).encode(),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise ModelError('Responses HTTP '+str(error.code)) from None
    except (OSError,ValueError) as error:
        raise ModelError('Responses transport/decode '+type(error).__name__) from None


class Astra:
    def __init__(self,run,geom,cfg,max_calls,max_usd,rank_attempts=2,transport=post):
        if cfg['endpoint']!='https://api.openai.com/v1/responses' or 'astra' not in cfg['model'].lower():
            raise ValueError('requires project-configured Astra on official endpoint')
        prices=[Decimal(cfg[k]) for k in ('input_usd_per_million','output_usd_per_million')]
        if any(not v.is_finite() or v<=0 for v in prices) or min(cfg['max_output_tokens'],cfg['max_request_context_tokens'],cfg['image_reserve_tokens_each'])<=0:
            raise ValueError('invalid model price or request bounds')
        self.run,self.geom,self.cfg,self.transport=run,geom,cfg,transport
        self.limit,self.money,self.attempts=max_calls,Decimal(str(max_usd)),rank_attempts
        if self.limit<0 or not self.money.is_finite() or self.money<0: raise ValueError('invalid allowance')
        self.provider='openai_responses' if transport is post else 'offline_responses_double'
        self.calls=0
        self.booked=self.reported=Decimal(0)
        self.previous=None
        self.context=0
        self.used=[]
        self.last_response=None
        self.deadline=None
        self.prefix=None
        self.last_rank_replayed=False

    def call(self,body,role,req,state,image_count=0,previous_context=0):
        cfg=self.cfg
        body=dict(model=cfg['model'],max_output_tokens=cfg['max_output_tokens'],
                  reasoning={'effort':cfg['reasoning_effort']},**body)
        audit=json.loads(json.dumps(body))
        for item in audit['input']:
            for unit in item.get('content',[]) if isinstance(item.get('content'),list) else []:
                if unit.get('type')=='input_image':
                    unit['image_url']='initial input PNG (hash recorded in views)'
        self.last_rank_replayed=False
        if self.prefix is not None and self.prefix.entries:
            if role!='rank': raise ModelError('stored rank prefix interrupted by a different request')
            return self.prefix.take(self,audit,req,state)
        bound=previous_context+len(json.dumps(audit,ensure_ascii=False).encode())+1024+cfg['image_reserve_tokens_each']*image_count
        price_in=Decimal(cfg['input_usd_per_million'])
        price_out=Decimal(cfg['output_usd_per_million'])
        reserve=(bound*price_in+cfg['max_output_tokens']*price_out)/1000000
        if bound>cfg['max_request_context_tokens'] or self.calls>=self.limit or self.booked+reserve>self.money:
            raise ModelError('context/call/cost limit before dispatch')
        timeout=cfg['response_timeout_seconds']
        if self.deadline is not None: timeout=min(timeout,self.deadline-time.monotonic())
        if timeout<=0: raise ModelError('deadline before dispatch')
        self.calls+=1
        self.booked+=reserve
        log=self.run/'api.jsonl'
        append(log,dict(kind='dispatch',provider=self.provider,number=self.calls,role=role,request_id=req,state_id=state,estimate_usd=str(reserve),
                        context_bound=bound,previous_response_id=body.get('previous_response_id'),request=audit))
        try: result=self.transport(body,cfg['endpoint'],timeout)
        except Exception as error:
            append(log,dict(kind='transport_error',request_id=req,error_type=type(error).__name__,detail=str(error)))
            raise ModelError('conversation or transport failed: '+str(error)) from None
        rid=result.get('id')
        if not rid: raise ModelError('missing response id')
        usage=result.get('usage') or {}
        cost=None
        if all(isinstance(usage.get(k),int) and usage[k]>=0 for k in ('input_tokens','output_tokens')):
            cost=(usage['input_tokens']*price_in+usage['output_tokens']*price_out)/1000000
            self.reported+=cost
            self.booked+=cost-reserve
        self.last_response=rid
        if role=='rank':
            self.previous=rid
            self.context=bound+cfg['max_output_tokens'] if not usage else int(usage.get('input_tokens',bound))+int(usage.get('output_tokens',cfg['max_output_tokens']))+1024
        raw=''.join(c['text'] for item in result.get('output',[]) if item.get('type')=='message'
                    for c in item.get('content',[]) if c.get('type')=='output_text')
        append(log,dict(kind='response',provider=self.provider,role=role,request_id=req,response_id=rid,returned_model=result.get('model'),
            usage=usage,estimated_usage_usd=None if cost is None else str(cost),raw_output=raw,status=result.get('status')))
        if result.get('status')!='completed': raise ValueError('incomplete response')
        return json.loads(raw)

    def rank(self,state,ids,feedback,hits):
        offered=[h['case_id'] for h in hits]
        issue=None
        for attempt in range(self.attempts):
            req=uuid.uuid4().hex
            guidance = [dict(case_id=h['case_id'], source_run=h['source_run'], delivery_format=h['delivery_format'],
                             lesson_sha256=h['lesson_sha256'], similarity=round(h['similarity'], 4),
                             match={k:round(v, 2) for k,v in h['components'].items()},
                             past_observation=h['past_observation'], astra_guidance=h['astra_guidance']) for h in hits]
            packet=dict(request_id=req,state=state,valid_candidates=ids,failure=feedback,guidance=guidance)
            if issue: packet['correction']=issue
            first=self.previous is None
            if first:
                packet['geometry']={k:self.geom[k] for k in ('assembly_id','coordinate_system','parts','nearby_relations')}
            content=[dict(type='input_text',text=json.dumps(packet,ensure_ascii=False))]
            if first:
                for name in ('top.png','oblique.png'):
                    path=self.run/'input'/name
                    content.append(dict(type='input_image',detail='low',image_url='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()))
            string={'type':'string'}
            array=lambda items:dict(type='array',items=items)
            fmt=textfmt('candidate_order',dict(request_id=string,state_id=string,ranking=array(dict(type='string',enum=ids)),applied_case_ids=array(string)))
            body=dict(instructions=RANK + (REPLAN if feedback is not None else ''),store=True,
                      input=[dict(role='user',content=content)],text=fmt)
            if not first: body['previous_response_id']=self.previous
            try:
                reply=self.call(body,'rank',req,state['state_id'],2 if first else 0,self.context)
                ranked,used=order(reply,ids,offered,req,state['state_id'])
                self.used=used
                return ranked,used
            except (TypeError,ValueError,KeyError) as error:
                issue=str(error)
                append(self.run/'api.jsonl',dict(kind='contract_rejection',request_id=req,reason=issue))
        raise ModelError('ranking contract exhausted: '+str(issue))

    def guidance(self,event,facts):
        optional={'type':['string','null']}
        fmt=textfmt('resolved_guidance',dict(decision={'type':'string','enum':['create','skip']},applies_when=optional,
            strategy=optional,evidence_refs={'type':'array','items':{'type':'string'}},skip_reason=optional))
        body=dict(store=False,instructions=GUIDE,text=fmt,input=[dict(role='user',content=json.dumps(dict(
            original_goal_resolved=True,accepted_chain_verified=True,target=event['target'],facts=facts),ensure_ascii=False))])
        reply=self.call(body,'guidance',uuid.uuid4().hex,event['node'])
        validate_guidance(reply,facts)
        return reply

class Fixture:
    def __init__(self,preferred=()):
        self.provider='fixture_order'
        self.preferred=list(preferred)
        self.calls=0
        self.booked=self.reported=0
        self.last_response=None
    def rank(self,state,ids,feedback,hits):
        return [p for p in self.preferred if p in ids]+sorted(set(ids)-set(self.preferred)),[]
    def guidance(self,event,facts):
        return dict(decision='skip',applies_when=None,strategy=None,evidence_refs=[],skip_reason='Fixture ranker does not author research guidance.')
