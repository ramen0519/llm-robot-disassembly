"""Reuse only historical Astra responses whose request and measured state match exactly."""
import copy
import json
from collections import deque

from .astra import ModelError, order
from .io import append, digest, location, read, sha


def records(path):
    with location(path).open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def comparable(request):
    value=copy.deepcopy(request)
    content=value['input'][0]['content'][0]
    packet=json.loads(content['text'])
    # Both IDs correlate a response to its own run. The physical and planning state,
    # all measurements, images, instructions, model, schema and parent response must match.
    packet.pop('request_id')
    packet['state'].pop('state_id')
    content['text']=packet
    return value


class RankPrefix:
    def __init__(self, source, destination):
        self.source=location(source)
        self.destination=location(destination)
        previous=read(self.source/'result.json')
        self.source_run=previous['run_id']
        if previous['rank_source']!='openai_responses':
            raise ModelError('rank prefix must come from a real Astra run')
        bundle=read(self.source/'export_v1.json')
        if bundle['run_id']!=self.source_run:
            raise ModelError('source export belongs to another run')
        for name in ('geometry.json','part_mapping.json','top.png','oblique.png'):
            key='input/'+name
            if not sha(self.source/key)==sha(self.destination/key)==bundle['artifacts'][key]:
                raise ModelError('rank prefix CAD or image mismatch: '+name)
        old_index = read(self.source/'frozen_index.json')
        new_index = read(self.destination/'frozen_index.json')
        if any(old_index.get(k)!=new_index.get(k) for k in ('index','relation_index','retrieval_method','delivery_format')):
            raise ModelError('rank prefix memory snapshot differs')
        old_physics=read(self.source/'physics.json')
        now_physics=read(self.destination/'physics.json')
        budgets={'elapsed_limit','composite_limit','path_limit','stability_limit'}
        if {k:v for k,v in old_physics.items() if k not in budgets}!={k:v for k,v in now_physics.items() if k not in budgets}:
            raise ModelError('rank prefix physics or seed differs')
        data=records(self.source/'api.jsonl')
        events=[e for e in records(self.source/'events.jsonl') if e['kind']=='rank' and e['source']=='openai_responses']
        sent={r['request_id']:r for r in data if r['kind']=='dispatch'}
        received={r['response_id']:r for r in data if r['kind']=='response'}
        if not events or len(sent)!=len(received) or len(events)!=len(sent) or len(sent)!=previous['api_calls']:
            raise ModelError('source must have a complete rank-only API ledger')
        self.entries=deque()
        self.count=0
        for event in events:
            response=received[event['model_response']]
            request=sent[response['request_id']]
            if (response['status']!='completed' or response['provider']!='openai_responses'
                    or request['provider']!='openai_responses' or request['role']!='rank' or response['role']!='rank'):
                raise ModelError('prefix contains a non-ranking or incomplete response')
            self.entries.append((request,response,event))

    def take(self, client, request, req_id, state_id):
        prior, response, event=self.entries[0]
        if comparable(prior['request'])!=comparable(request):
            raise ModelError('stored ranking differs from current request; no API call sent')
        raw=json.loads(response['raw_output'])
        ranked, used=order(raw,event['eligible'],event['offered'],prior['request_id'],prior['state_id'])
        if ranked!=event['ranking'] or used!=event['applied'] or event['state']['state_id']!=prior['state_id']:
            raise ModelError('historical ranking does not match its source state')
        if response['returned_model']!=request['model'] or prior['previous_response_id']!=client.previous:
            raise ModelError('historical model or conversation differs')
        usage=response['usage']
        if not all(type(usage.get(k)) is int and usage[k]>=0 for k in ('input_tokens','output_tokens')):
            raise ModelError('historical conversation token counts unavailable')
        self.entries.popleft()
        self.count+=1
        client.last_response=client.previous=response['response_id']
        client.context=usage['input_tokens']+usage['output_tokens']+1024
        client.last_rank_replayed=True
        append(self.destination/'api.jsonl',dict(kind='stored_rank_reuse',role='rank',
               source_run=self.source_run,source_response_id=response['response_id'],request_id=req_id,state_id=state_id,
               comparable_request_sha256=digest(comparable(request)),source_usage_estimate_usd=response['estimated_usage_usd'],
               new_api_calls=0,new_usd='0'))
        return dict(raw,request_id=req_id,state_id=state_id)
