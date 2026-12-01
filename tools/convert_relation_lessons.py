"""Convert verified archived recoveries and replay failure-only queries without a provider or simulator."""
import argparse
import json
from collections import Counter
from contextlib import closing
from functools import lru_cache
import os
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).absolute().parents[1]
sys.path.insert(0,str(ROOT))
from caseplanner import CASE_COLLECTION
from caseplanner.images import Scene
from caseplanner.io import digest, location, read, sha, write
from caseplanner.memory import Library, validate_guidance, verified
from caseplanner.relation_lessons import entry, make_lesson, publish_supplement, read_supplement, retrieve
from caseplanner.relations import Geometry, METHOD, RANKING


def source_dir(value):
    if os.name=='nt' and value.startswith('/mnt/f/'):
        value='F:/'+value[len('/mnt/f/'):]
    return location(value)


@lru_cache(maxsize=2)
def inputs(run):
    folder=run/'input'
    files={name:sha(folder/name) for name in ('geometry.json','part_mapping.json','surface_distances.json')}
    for m in read(folder/'part_mapping.json').values():
        if sha(folder/m['native_mesh'])!=m['native_mesh_sha256']:
            raise ValueError('source native mesh differs from its recorded hash')
    scene=Scene(folder)
    distances=read(folder/'surface_distances.json')
    measured=sorted((r for r in distances if r.get('within_tolerance') is True),key=lambda r: sorted(r['parts']))
    registered=sorted(scene.geom['nearby_relations'],key=lambda r: sorted(r['parts']))
    geom=Geometry(scene,distances)
    ids=set(scene.meshes)
    if (len(geom.distances)!=len(ids)*(len(ids)-1)//2 or len(distances)!=len(geom.distances)
            or any(len(pair)!=2 or not pair.issubset(ids) for pair in geom.distances)
            or measured!=registered):
        raise ValueError('CAD distance table does not match the original geometry')
    attempts={a['id']:a for a in read(run/'attempts.json')}
    files['attempts.json']=sha(run/'attempts.json')
    return geom,attempts,files


def convert(raw, store):
    cid=raw['id']
    bundle=read(store/cid/'case.json')
    if digest(bundle)!=raw['bundle_sha256']:
        raise ValueError('bundle hash mismatch: '+cid)
    if raw.get('relation_sha256'):
        return None  # Already registered natively with this schema.
    event, guide=bundle['event'],bundle['guidance']
    if (bundle['collection']!=CASE_COLLECTION or
            (bundle['domain'].startswith('research') and event.get('guidance_provider')!='openai_responses')):
        raise ValueError('unexpected lesson provenance')
    run=source_dir(bundle['source_dir'])
    geom,attempts,files=inputs(run)
    recorded=bundle['raw_artifacts']
    for filename in ('geometry.json','part_mapping.json'):
        if files[filename]!=recorded['input/'+filename]:
            raise ValueError('CAD has changed: '+filename)
    if ('input/surface_distances.json' in recorded and
            files['surface_distances.json']!=recorded['input/surface_distances.json']):
        raise ValueError('saved surface distances have changed')
    def check(key):
        rel='checks/'+key+'.json'
        if sha(run/rel)!=recorded[rel]:
            raise ValueError('original detector bytes differ: '+key)
        return read(run/rel)
    chain=event['chain']
    target=event['target']
    if (cid!=event['id'] or raw['run_id']!=event['run_id'] or raw['family']!=bundle['family']
            or not validate_guidance(guide,bundle['facts']) or event['state']!='resolved'
            or not verified(chain,event['node'],target)):
        raise ValueError('unverified recovery: '+cid)
    rep=event['representative']; failure=check(rep['check_id'])
    before=set(chain[0]['before'])
    attempt=attempts[failure['attempt']]
    if (failure['id']!=rep['check_id'] or failure['passed'] is not False or failure['target']!=target or rep['target_part']!=target
            or failure['stage']!=rep['stage'] or failure['outcome']!=rep['outcome'] or failure['evidence']!=rep['evidence']
            or attempt['parent_uid']!=event['node'] or set(attempt['before'])!=before
            or (rep.get('representative_attempt') and rep['representative_attempt']!=attempt['id'])):
        raise ValueError('failure does not match original check: '+cid)
    required={'failure',chain[-1]['attempt']}
    if not required.issubset(guide['evidence_refs']):
        raise ValueError('missing original failure or final acceptance reference')
    for step in chain:
        a=attempts[step['attempt']]
        if (step['attempt_index']<=event['failure_attempt_index'] or a['accepted'] is not True
                or a['part']!=step['part'] or a['parent_uid']!=step['parent_uid']
                or set(a['before'])!=set(step['before']) or set(a['after'])!=set(step['after'])):
            raise ValueError('source acceptance differs: '+step['attempt'])
        def passed(k, stage):
            c=check(k)
            return (k in a['checks'] and c['passed'] is True and c['stage']==stage and
                    c['attempt']==step['attempt'] and c['target']==step['part'])
        if not passed(step['path_check'],'path') or not any(passed(k,'stability') for k in step['stability_checks']):
            raise ValueError('path/stability check missing: '+step['attempt'])
    lesson=make_lesson(event,guide,geom.failure(rep,before),geom)
    if not lesson:
        raise ValueError('insufficient evidence for a transferable relation: '+cid)
    lesson['source_files_sha256']=files
    return entry(raw['bundle_sha256'],lesson)


def replay_run(run, library):
    geom,attempts,_=inputs(run)
    result=[]
    for e in read(run/'incidents.json'):
        obs=e['representative']
        record=read(run/('checks/'+obs['check_id']+'.json')) if obs.get('check_id') else None
        if record is None:
            result.append(dict(incident=e['id'],available=False,hits=[]))
            continue
        a=attempts[record['attempt']]
        if (a['parent_uid']!=e['node'] or record['target']!=obs['target_part'] or record['passed'] is not False
                or record['stage']!=obs['stage'] or record['outcome']!=obs['outcome'] or record['evidence']!=obs['evidence']):
            raise ValueError('replay failure/state mismatch')
        query=geom.failure(obs,a['before'])
        result.append(dict(incident=e['id'],check=record['id'],target=record['target'],stage=record['stage'],
                           outcome=record['outcome'],available=query is not None,hits=library.search_relations(query)))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--domain',default='research_asap')
    parser.add_argument('--frozen-index',type=Path)
    parser.add_argument('--replay-run',type=Path)
    args=parser.parse_args()
    store=location(args.store); output=location(args.output)
    if not (store/'index.sqlite').is_file(): raise ValueError('existing case library required')
    output.mkdir(parents=True,exist_ok=False)
    before=Library(store,domain=args.domain,frozen_file=args.frozen_index)
    pending={}
    for raw in before.frozen:
        row=convert(raw,store)
        if row: pending[raw['id']]=row
    # Readers see either the previous complete JSON or the next. Re-running is idempotent.
    with closing(sqlite3.connect(str(store/'index.sqlite'),timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        old=read_supplement(store,args.domain,CASE_COLLECTION)
        publish_supplement(store,args.domain,CASE_COLLECTION,old,pending)
    # A concurrent new registration cannot enter this conversion or its evaluation replay.
    base={k:v for k,v in before.snapshot().items() if k in ('collection','domain','index','case_ids','records')}
    write(output/'source_membership.json',base)
    after=Library(store,domain=args.domain,frozen_file=output/'source_membership.json')
    selected={r['id']:r['family'] for r in before.frozen}
    cards={cid:after.relations[cid] for cid in selected}
    counts=Counter(c['failure']['stage'] for _,c in cards.values())
    replays=[]
    for cid,(_,card) in cards.items():
        others={k:v for k,v in cards.items() if selected[k]!=selected[cid]}
        hits=retrieve(others,card['failure'])
        replays.append(dict(case_id=cid,source_family=selected[cid],stage=card['failure']['stage'],
                            hit_ids=[h['case_id'] for h in hits],scores=[h['similarity'] for h in hits]))
    write(output/'leave_product_out.json',replays)
    if args.replay_run:
        run=location(args.replay_run)
        evaluation_settings=read(run/'settings.json')
        family=evaluation_settings['family']
        geom=read(run/'input/geometry.json')
        parent=(geom.get('cad_intake') or {}).get('parent_sha256')
        eligible=[r for r in after.frozen if r['family']!=family and not (parent and r.get('parent_sha256')==parent)]
        ids=[r['id'] for r in eligible]
        filtered=dict(base,case_ids=ids,records=[r for r in base['records'] if r['id'] in set(ids)],
                      index=digest(dict(collection=CASE_COLLECTION,domain=args.domain,
                                        records=[[r['id'],r['bundle_sha256']] for r in eligible])))
        write(output/'replay_membership.json',filtered)
        candidates=Library(store,domain=args.domain,excluded={family},excluded_source=parent,
                           frozen_file=output/'replay_membership.json')
        write(output/'failure_replay.json',dict(source=str(run),excluded_family=family,
              snapshot=candidates.snapshot(),queries=replay_run(run,candidates)))
    write(output/'frozen_index.json',after.snapshot())
    report=dict(method=METHOD,source_index=before.index,relation_index=after.relation_index,
                converted=len(pending),added=sum(cid not in old for cid in pending),source_families=len(set(selected.values())),
                stages=dict(counts),unknown_blocker=sum(c['failure']['stage']=='path' and c['confirmed_obstruction'] is None for _,c in cards.values()),
                leave_family_out_queries=len(replays),with_hits=sum(bool(r['hit_ids']) for r in replays),
                ranking_policy=RANKING,provider_calls=0,physics_runs=0,measured_online_performance=False)
    write(output/'verification.json',report)
    print(json.dumps(report))


if __name__=='__main__': main()
