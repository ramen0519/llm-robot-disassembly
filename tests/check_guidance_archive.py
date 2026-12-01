"""Audit archived source text against the actual ranking transport. Network and physics are not used."""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from caseplanner.astra import Astra
from caseplanner.io import digest, location, read, write
from caseplanner.memory import Library
from caseplanner.relation_lessons import DELIVERY, retrieve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('store','migration','run','output'):
        parser.add_argument('--'+name, type=location, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    folder = args.output/'input'
    folder.mkdir()
    for name in ('top.png','oblique.png'):
        shutil.copyfile(args.run/'input'/name, folder/name)
    config = read(ROOT/'configs/astra_6_2_medium_evaluation.json')
    library = Library(args.store, domain='research_asap', frozen_file=args.migration/'frozen_index.json')
    recorded = read(args.migration/'failure_replay.json')
    replay_file = args.output/'replay_frozen_index.json'
    write(replay_file,recorded['snapshot'])
    restricted = Library(args.store, excluded={recorded['excluded_family']}, domain='research_asap', frozen_file=replay_file)
    queries = {r['check']:r for r in recorded['queries'] if r.get('available')}
    current_body = {}
    def capture(body, endpoint, timeout):
        packet = json.loads(body['input'][0]['content'][0]['text'])
        current_body['packet'] = packet
        answer = dict(request_id=packet['request_id'], state_id=packet['state']['state_id'],
                      ranking=packet['valid_candidates'], applied_case_ids=[])
        return dict(id='offline_'+packet['request_id'], status='completed',
                    usage=dict(input_tokens=100,output_tokens=20),
                    output=[dict(type='message',content=[dict(type='output_text',text=json.dumps(answer))])])
    geom = read(args.run/'input/geometry.json')
    lines = [json.loads(line) for line in (args.run/'events.jsonl').read_text(encoding='utf8').splitlines()]
    initial = next(e for e in lines if e['kind']=='rank' and e['reason']=='initial')
    model = Astra(args.output,geom,config,len(library.relations)+len(queries)+1,'100',1,transport=capture)
    model.rank(initial['state'],initial['eligible'],None,[])
    checks = []
    def verify(state, candidates, feedback, hits, kind):
        model.rank(state,candidates,feedback,hits)
        items = current_body['packet']['guidance']
        assert [i['case_id'] for i in items] == [h['case_id'] for h in hits]
        for item in items:
            bundle = read(args.store/item['case_id']/'case.json')
            source = bundle['guidance']
            expected = {k:source[k] for k in ('applies_when','strategy','evidence_refs')}
            assert item['astra_guidance']==expected and item['delivery_format']==DELIVERY
            assert item['source_run']==bundle['source_run']
            accepted = bundle['event']['chain']
            evidence = item['past_observation']
            assert [s['attempt'] for s in evidence['accepted_removals']]==[s['attempt'] for s in accepted]
            assert evidence['target_pass']['path_check']==accepted[-1]['path_check']
            assert evidence['target_pass']['stability_checks']==accepted[-1]['stability_checks']
            checks.append(dict(kind=kind,case_id=item['case_id'],source_text_sha256=digest(expected),
                               delivered_text_sha256=digest(item['astra_guidance']),steps=len(accepted)))
    # Isolate each source to prove complete coverage, independent of top-three competition.
    for cid,pair in library.relations.items():
        query = pair[1]['failure']
        verify({'state_id':'offline'},['candidate'],{'result':query['stage']+'/'+query['outcome']},
               retrieve({cid:pair},query),'individual_source')
    last, seen = None, set()
    for e in lines:
        if e['kind']=='target_exhausted':
            last = e['lookup']
        if e['kind']=='rank' and e['reason']=='target_exhausted' and last and last['check_id'] in queries:
            check = last['check_id']
            hits = restricted.search_relations(last['failure_relation'])
            assert [h['case_id'] for h in hits]==[h['case_id'] for h in queries[check]['hits']]
            verify(e['state'],e['eligible'],e['feedback'],hits,'observed_replan/'+check)
            seen.add(check)
            last=None
    assert set(queries)==seen
    report=dict(source_cases=len(library.relations), archived_replans=len(seen), delivered_items=len(checks),
                archive_occurrences=sum(c['kind']!='individual_source' for c in checks),
                max_chain_steps=max((c['steps'] for c in checks),default=0),
                local_transport_calls=model.calls,external_calls=0,physics_runs=0,checks=checks)
    write(args.output/'verification.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='checks'}))

if __name__=='__main__':
    main()
