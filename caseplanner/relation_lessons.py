"""Evidence-linked lessons for the relation retriever, including immutable legacy conversions."""
import json
import os
import tempfile
from pathlib import Path

from .io import digest, location, read
from .relations import METHOD, RANKING, compare

SUPPLEMENT = 'relational_lessons_v1.json'


def shape_text(part):
    _, middle, short = part['spread_ratio']
    if middle < .48:
        form = '한 방향으로 긴'
    elif short < .45 * middle:
        form = '한 방향으로 얇은'
    else:
        form = '세 방향에 부피감이 있는' if short >= .67 else '세 방향의 퍼짐이 다른'
    return '{} 부품(표면 퍼짐비 1:{:.2f}:{:.2f})'.format(form, middle, short)


def gap_text(pair):
    gap = pair['surface_gap_mm']
    return '0.001 mm 미만' if gap < .001 else '{:.3g} mm'.format(gap)


def placement_text(pair):
    align = pair['axis_alignment'][0]
    if align is not None and align >= .85:
        direction = '대상 긴 축 쪽'
    elif align is not None and align <= .35:
        direction = '대상 긴 축의 옆쪽'
    else:
        direction = None
    pos = '크기 대비 중심거리 {:.2f}, 표면 간격 {}'.format(pair['center_distance_scaled'], gap_text(pair))
    return (direction + ', ' + pos) if direction else pos


def make_lesson(event, guide, query, geometry):
    if not query or not event['chain'] or event['state'] != 'resolved':
        return None
    chain = event['chain']
    target = event['target']
    obs = event['representative']
    if (query['target']['part_id'] != target or (query['stage'],query['outcome']) != (obs['stage'],obs['outcome'])
            or chain[-1]['part'] != target):
        raise ValueError('relation evidence belongs to another incident')
    roles = {n['part']['part_id'] for n in query['neighbours']}
    steps = []
    for step in chain:
        p = step['part']
        steps.append(dict(part_id=p, attempt=step['attempt'], path_check=step['path_check'],
                          stability_checks=step['stability_checks'], observed_role=p in roles,
                          additional_support_count=len(step['additional_support']),
                          initial_pair=geometry.pair(target,p) if p != target else None))
    # The writer identifies evidence; select the earliest cited, accepted intermediate on this branch.
    cited = [s for s in steps[:-1] if s['attempt'] in guide['evidence_refs']]
    if not cited:
        return None
    focus = cited[0]
    neighbours = sorted(query['neighbours'], key=lambda r: (r['surface_gap_mm'],r['center_distance_mm'],r['part']['part_id']))
    near = neighbours[0]
    observed = {'path_search_failed':'경로 탐색 실패', 'stability_failed':'잔여 안정성 검사 실패',
                'initial_disconnected':'잔여 부품의 초기 연결 검사 실패', 'timeout':'검사 시간 초과'}[query['outcome']]
    role = '경로 검사 종료 시 가까웠던' if query['stage']=='path' else '안정성 검사기가 지목한'
    when = '{}에서 {}. {} 부품 {}개 중 초기 CAD 표면 간격이 가장 작은 것은 {} ({})였다.'.format(
        shape_text(query['target']), observed, role, len(roles), shape_text(near['part']), placement_text(near))
    action = focus['initial_pair']
    qualifier = ('그중 ' if focus['observed_role'] else '초기 배치에서 ')
    strategy = '{}{} ({})에 해당하는 후보를 목표보다 앞서 시험하는 방안을 검토한다. '.format(
        qualifier, shape_text(action['part']), placement_text(action))
    strategy += '이 사례에서 다른 부품 {}개를 제거한 뒤 원래 목표의 경로·안정성 검사가 통과했다.'.format(len(steps)-1)
    return dict(schema=METHOD, case_id=event['id'], source_run=event['run_id'],
                origin_node=event['node'], origin_check=obs['check_id'], failure=query,
                confirmed_obstruction=None, verified_recovery=steps, focus_attempt=focus['attempt'],
                evidence_refs=list(guide['evidence_refs']),
                wording_source='deterministic rendering of measured CAD and cited accepted steps',
                applies_when=when, strategy=strategy)


def entry(bundle_hash, lesson):
    return dict(bundle_sha256=bundle_hash, lesson_sha256=digest(lesson), lesson=lesson)


def read_supplement(root, domain, collection):
    path = location(root / SUPPLEMENT)
    if not path.is_file():
        return {}
    data = read(path)
    if (data.get('schema'),data.get('domain'),data.get('collection')) != (METHOD,domain,collection):
        raise ValueError('wrong relational lesson library')
    if data.get('records_sha256') != digest(data['records']):
        raise ValueError('converted lesson set failed integrity check')
    return data['records']


def publish_supplement(root, domain, collection, old, additions):
    """Caller holds the existing case store write lock. Publish the whole conversion as one file."""
    records = dict(old)
    for cid, record in additions.items():
        if cid in records and records[cid] != record:
            raise ValueError('conflicting conversion of existing lesson: '+cid)
        records[cid] = record
    if records == old:
        return
    data = dict(schema=METHOD,domain=domain,collection=collection,records_sha256=digest(records),records=records)
    path = location(root/SUPPLEMENT)
    with tempfile.NamedTemporaryFile(dir=str(path.parent), suffix='.tmp', delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open('w',encoding='utf8') as stream:
            json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(tmp),str(path))
    finally:
        if tmp.exists():
            tmp.unlink()


def freeze_relations(root, domain, collection, frozen, enabled, pin=None):
    available = read_supplement(root, domain, collection) if enabled and frozen else {}
    wanted = None
    if pin is not None and enabled and ('relation_index' in pin or 'relation_records' in pin):
        if pin.get('retrieval_method') != METHOD or pin.get('ranking_policy') != RANKING:
            raise ValueError('unexpected pinned retrieval method')
        pairs = pin['relation_records']
        wanted = dict(pairs)
        if len(wanted) != len(pairs) or pin.get('relation_index') != relation_digest(pin['index'],pairs):
            raise ValueError('invalid pinned relational snapshot')
    cards = {}
    for raw in frozen:
        cid = raw['id']
        if wanted is not None and cid not in wanted:
            continue
        row = available.get(cid)
        if raw.get('relation_sha256') or row:
            bh = raw['bundle_sha256']
            bundle = read(root/cid/'case.json')
            if digest(bundle) != bh:
                raise ValueError('source bundle integrity error: '+cid)
            if raw.get('relation_sha256'):
                row = dict(bundle_sha256=bh,lesson_sha256=raw['relation_sha256'],lesson=bundle['relation_lesson'])
            card, h = row['lesson'], row['lesson_sha256']
            if (row['bundle_sha256'] != bh or digest(card) != h or card['case_id'] != cid or card['schema']!=METHOD
                    or card['source_run']!=raw['run_id'] or (card['failure']['stage'],card['failure']['outcome'])!=(raw['stage'],raw['outcome'])):
                raise ValueError('lesson provenance mismatch: '+cid)
            if wanted is not None and wanted[cid] != h:
                raise ValueError('pinned relational lesson changed: '+cid)
            cards[cid] = (h,card)
    if wanted is not None and set(cards) != set(wanted):
        raise ValueError('pinned relational lesson missing or excluded')
    return cards


def relation_digest(base_index, pairs):
    return digest(dict(method=METHOD,ranking=RANKING,source_index=base_index,records=pairs))


def retrieve(cards, query):
    hits=[]
    if not query:
        return hits
    for cid, (checksum, card) in cards.items():
        result=compare(query,card['failure'])
        if result is None:
            continue
        hits.append(dict(case_id=cid,source_run=card['source_run'],lesson_sha256=checksum,
                         similarity=result[0],components=result[1],applies_when=card['applies_when'],
                         strategy=card['strategy']))
    selected=[]
    offered=set()
    for hit in sorted(hits,key=lambda hit:(-hit['similarity'],hit['case_id'])):
        text=(hit['applies_when'],hit['strategy'])
        if text not in offered:
            selected.append(hit)
            offered.add(text)
            if len(selected)==3:
                break
    return selected
