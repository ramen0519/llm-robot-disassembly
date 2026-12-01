"""Evidence-linked lessons for the relation retriever, including immutable legacy conversions."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from .guidance import validate_guidance, verified
from .io import digest, location, read
from .relations import METHOD, RANKING, compact_query, compare

LEGACY_SUPPLEMENT = 'relational_lessons_v1.json'
SUPPLEMENT = 'relational_lessons_v2.json'
DELIVERY = 'astra-verbatim-guidance/v2'
MEMBERSHIP = 'case-membership-only/v1'


class Unavailable(ValueError):
    """A case lacks eligible source material. Its original record stays in the library."""


def original_guidance(guide, facts, chain):
    if not isinstance(guide, dict):
        raise Unavailable('missing_original_guidance')
    if not isinstance(facts, dict):
        raise Unavailable('missing_source_facts')
    try:
        created = validate_guidance(guide, facts)
    except ValueError as error:
        raise Unavailable('invalid_original_guidance: ' + str(error)) from error
    if not created:
        raise Unavailable('author_skipped')
    refs = guide['evidence_refs']
    attempts = [s['attempt'] for s in chain]
    if ('failure' not in refs or attempts[-1] not in refs or not set(refs).intersection(attempts[:-1])
            or not set(refs).issubset({'failure', *attempts})):
        raise Unavailable('missing_or_unmatched_recovery_reference')
    return dict(applies_when=guide['applies_when'], strategy=guide['strategy'], evidence_refs=list(refs))


def assemble(event, guide, facts, query, steps):
    chain, target, obs = event['chain'], event['target'], event['representative']
    if event['state'] != 'resolved' or not verified(chain, event['node'], target):
        raise Unavailable('unverified_recovery')
    if not query or not query.get('neighbours') or not obs.get('check_id'):
        raise Unavailable('missing_failure_relation_or_check')
    boundary = event.get('failure_attempt_index', 0)
    if boundary and any(s.get('attempt_index', 0) <= boundary for s in chain):
        raise Unavailable('recovery_precedes_failure')
    if len(chain) != len(steps) or not all(s.get('path_check') and s.get('stability_checks') for s in chain):
        raise Unavailable('missing_verified_checks')
    source = original_guidance(guide, facts, chain)
    present = sorted(chain[0]['before'])
    roles = {n['part']['part_id'] for n in query['neighbours']}
    stage = obs['stage']
    observed = ((obs.get('evidence') or {}).get('returned_part_ids') if stage == 'stability'
                else obs.get('endpoint_neighbour_ids', obs.get('related')))
    expected_role = 'reported_by_stability_check' if stage == 'stability' else 'near_at_path_endpoint'
    if (obs.get('target_part') != target or query['target']['part_id'] != target
            or (query['stage'], query['outcome'], query['role']) != (stage, obs['outcome'], expected_role)
            or roles != set(observed or ()) or not roles.issubset(set(present) - {target})):
        raise ValueError('failure relation differs from the source observation')
    for accepted, proof in zip(chain, steps):
        part = accepted['part']
        pair = proof['initial_pair']
        if (proof['attempt'] != accepted['attempt'] or proof['part_id'] != part
                or proof['path_check'] != accepted['path_check'] or proof['stability_checks'] != accepted['stability_checks']
                or proof['observed_role'] != (part in roles) or proof['additional_support_count'] != len(accepted['additional_support'])
                or ((pair is None) != (part == target))
                or (pair is not None and pair['part']['part_id'] != part)):
            raise ValueError('recovery relation differs from accepted step: ' + accepted['attempt'])
    return dict(schema=METHOD, delivery_format=DELIVERY, case_id=event['id'], source_run=event['run_id'],
                origin_node=event['node'], origin_check=obs['check_id'], present_at_failure=present,
                failure=query, confirmed_obstruction=None, verified_recovery=steps, astra_guidance=source)


def make_lesson(event, guide, query, geometry, facts=None):
    if not query or event['state'] != 'resolved' or not event['chain']:
        return None
    chain, target = event['chain'], event['target']
    if facts is None:
        # Independent offline writers can pass just the cited detector and accepted attempt keys.
        facts = {'failure': event['representative'], **{s['attempt']: s for s in chain}}
    roles = {n['part']['part_id'] for n in query['neighbours']}
    steps = [dict(part_id=s['part'], attempt=s['attempt'], path_check=s['path_check'],
                  stability_checks=s['stability_checks'], observed_role=s['part'] in roles,
                  additional_support_count=len(s['additional_support']),
                  initial_pair=geometry.pair(target, s['part']) if s['part'] != target else None)
             for s in chain]
    try:
        return assemble(event, guide, facts, query, steps)
    except Unavailable:
        return None


def delivery_item(card):
    """Every past part and check is scoped by source_run and case_id."""
    query = card['failure']
    authored = card['astra_guidance']
    steps = card['verified_recovery']
    chain = []
    for s in steps:
        step = dict(part_id=s['part_id'], attempt=s['attempt'], additional_support=s['additional_support_count'])
        if s['attempt'] in authored['evidence_refs'] and s['initial_pair'] is not None:
            p = s['initial_pair']
            step['reported_or_near'] = s['observed_role']
            step['initial_cad'] = dict(spread_ratio=[round(v, 2) for v in p['part']['spread_ratio']],
                                       radius_ratio=round(p['radius_ratio'], 2),
                                       center_distance_scaled=round(p['center_distance_scaled'], 2),
                                       surface_gap_mm=round(p['surface_gap_mm'], 3),
                                       axis_alignment=[None if v is None else round(v, 2) for v in p['axis_alignment']])
        chain.append(step)
    final = steps[-1]
    observation = dict(stage=query['stage'], outcome=query['outcome'], failure_check=card['origin_check'],
                       present_at_failure=card['present_at_failure'], initial_cad=compact_query(query),
                       observed_part_ids=[n['part']['part_id'] for n in query['neighbours']],
                       accepted_removals=chain, target_pass=dict(part_id=final['part_id'], attempt=final['attempt'],
                           path_check=final['path_check'], stability_checks=final['stability_checks']))
    return dict(case_id=card['case_id'], source_run=card['source_run'], delivery_format=DELIVERY,
                past_observation=observation, astra_guidance=authored)


def entry(bundle_hash, lesson):
    return dict(bundle_sha256=bundle_hash, lesson_sha256=digest(lesson), lesson=lesson)


def read_supplement(root, domain, collection, legacy=False):
    path = location(root / (LEGACY_SUPPLEMENT if legacy else SUPPLEMENT))
    if not path.is_file():
        return {}
    data = read(path)
    if (data.get('schema'),data.get('domain'),data.get('collection')) != (METHOD if legacy else DELIVERY,domain,collection):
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
    data = dict(schema=DELIVERY,domain=domain,collection=collection,records_sha256=digest(records),records=records)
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


def required_checks(event):
    obs = event['representative']
    yield obs['check_id'], event['target'], obs['stage'], False, obs.get('representative_attempt'), obs['outcome']
    for s in event['chain']:
        yield s['path_check'], s['part'], 'path', True, s['attempt'], None
        for key in s['stability_checks']:
            yield key, s['part'], 'stability', True, s['attempt'], None


def check_file(key):
    if not isinstance(key, str) or not key or not all(c.isalnum() or c in '_-' for c in key):
        raise Unavailable('invalid_detector_reference')
    return 'checks/' + key + '.json'


def verify_checks(event, directory, hashes):
    for key, part, stage, passed, attempt, outcome in required_checks(event):
        name = check_file(key)
        if name not in hashes:
            raise Unavailable('missing_archived_check_reference')
        path = location(directory/name)
        if not path.is_file():
            raise Unavailable('missing_archived_check_file')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise ValueError('archived check integrity error: ' + key)
        observation = json.loads(data)
        if (observation.get('id') != key or observation.get('stage') != stage or observation.get('target') != part
                or observation.get('passed') is not passed or (attempt and observation.get('attempt') != attempt)
                or (outcome and observation.get('outcome') != outcome)):
            raise ValueError('archived check differs from recorded recovery: ' + key)


def adapt_card(bundle, card):
    """Read V1 measurements or V2 records. The archived author response is the only text source."""
    try:
        event = bundle['event']
        if bundle.get('domain', '').startswith('research') and event.get('guidance_provider') != 'openai_responses':
            raise Unavailable('missing_research_author_provenance')
        if ('delivery_format' in card and card['delivery_format'] != DELIVERY) or card['schema'] != METHOD:
            raise ValueError('unsupported lesson format')
        if (card['case_id'], card['source_run'], card['origin_node'], card['origin_check']) != (
                event['id'], event['run_id'], event['node'], event['representative']['check_id']):
            raise ValueError('case origin differs from source evidence')
        facts = bundle.get('facts')
        if not isinstance(facts, dict) or not isinstance(facts.get('failure'), dict):
            raise Unavailable('missing_source_facts')
        if facts['failure']['check'] != card['origin_check']:
            raise ValueError('guidance facts point to another failure check')
        for step in event['chain']:
            fact = facts.get(step['attempt'])
            if not isinstance(fact, dict):
                raise Unavailable('missing_accepted_step_facts')
            if (fact['part'], fact['path'], fact['stability'], fact['accepted']) != (
                    step['part'], step['path_check'], step['stability_checks'], True):
                raise ValueError('guidance facts point to another accepted removal')
        output = assemble(event, bundle.get('guidance'), facts, card['failure'], card['verified_recovery'])
        if 'source_files_sha256' in card:
            output['source_files_sha256'] = card['source_files_sha256']
        if 'delivery_format' in card and card != output:
            raise ValueError('stored delivery content differs from its original guidance or evidence')
        return output
    except KeyError as error:
        raise Unavailable('missing_source_field: ' + str(error.args[0])) from error


def freeze_relations(root, domain, collection, frozen, enabled, pin=None):
    wanted = None
    if pin is not None and pin.get('snapshot_type') != MEMBERSHIP:
        if pin.get('delivery_format') != DELIVERY:
            raise ValueError('incompatible lesson delivery snapshot: create a new frozen_index.json from the source library')
        if pin.get('retrieval_method') != METHOD or pin.get('ranking_policy') != RANKING:
            raise ValueError('unexpected pinned retrieval method')
        pairs = pin['relation_records']
        wanted = dict(pairs)
        if len(wanted) != len(pairs) or pin.get('relation_index') != relation_digest(pin['index'], pairs):
            raise ValueError('invalid pinned relational snapshot')
    elif pin is not None and any(k in pin for k in ('delivery_format', 'relation_index', 'relation_records')):
        raise ValueError('a membership manifest cannot override a delivery snapshot')
    if not enabled:
        return {}, {}
    legacy = read_supplement(root, domain, collection, legacy=True) if frozen else {}
    latest = read_supplement(root, domain, collection) if frozen else {}
    cards, excluded = {}, {}
    for raw in frozen:
        cid = raw['id']
        if wanted is not None and cid not in wanted:
            excluded[cid] = pin.get('relation_exclusions', {}).get(cid, 'outside_pinned_delivery_set')
            continue
        supplements = [bank[cid] for bank in (legacy, latest) if cid in bank]
        if not raw.get('relation_sha256') and not supplements:
            excluded[cid] = 'missing_relation_evidence'
            continue
        try:
            bundle = read(root/cid/'case.json')
            if digest(bundle) != raw['bundle_sha256']:
                raise ValueError('source bundle integrity error: ' + cid)
            if (bundle['domain'], bundle['collection'], bundle['family'], bundle['source_run']) != (
                    domain, collection, raw['family'], raw['run_id']):
                raise ValueError('case archive provenance mismatch: ' + cid)
            if 'guidance' in raw and 'guidance' in bundle and raw['guidance'] != bundle['guidance']:
                raise ValueError('author response differs from manifest: ' + cid)
            # A native hash authenticates its archived record, including legacy native records.
            records = []
            if raw.get('relation_sha256'):
                records.append((raw['relation_sha256'], bundle['relation_lesson']))
            for row in supplements:
                if row['bundle_sha256'] != raw['bundle_sha256']:
                    raise ValueError('relation evidence belongs to another bundle: ' + cid)
                records.append((row['lesson_sha256'], row['lesson']))
            canonical = None
            for recorded_hash, source in records:
                if (digest(source) != recorded_hash or source['case_id'] != cid or source['source_run'] != raw['run_id']
                        or (source['failure']['stage'], source['failure']['outcome']) != (raw['stage'], raw['outcome'])):
                    raise ValueError('lesson provenance mismatch: ' + cid)
                adapted = adapt_card(bundle, source)
                if canonical is not None and canonical != adapted:
                    raise ValueError('native and derived lesson disagree: ' + cid)
                canonical = adapted
            verify_checks(bundle['event'],root/cid/'evidence',bundle.get('raw_artifacts', {}))
            # Bind both the unrounded search geometry and the exact static model payload.
            h = digest(dict(card=canonical, delivered=delivery_item(canonical)))
        except (Unavailable, FileNotFoundError, KeyError) as error:
            if isinstance(error, FileNotFoundError):
                reason = 'missing_source_bundle'
            elif isinstance(error, KeyError):
                reason = 'missing_source_field: ' + str(error.args[0])
            else:
                reason = str(error)
            excluded[cid] = reason
            continue
        if wanted is not None and h != wanted[cid]:
            raise ValueError('pinned relational lesson changed: ' + cid)
        cards[cid] = h, canonical
    if wanted is not None and set(cards) != set(wanted):
        raise ValueError('pinned relational lesson missing or excluded: ' + str(excluded))
    return cards, excluded


def relation_digest(base_index, pairs):
    return digest(dict(method=METHOD, ranking=RANKING, delivery_format=DELIVERY, source_index=base_index, records=pairs))


def retrieve(cards, query):
    if not query:
        return []
    matches = []
    for cid, (checksum, card) in cards.items():
        score = compare(query, card['failure'])
        if score is not None:
            matches.append((score[0], cid, score[1], checksum, card))
    selected, offered = [], set()
    for similarity, cid, components, checksum, card in sorted(matches, key=lambda row: (-row[0], row[1])):
        guide = card['astra_guidance']
        identity = (guide['applies_when'], guide['strategy'], tuple(guide['evidence_refs']))
        if identity in offered:
            continue
        offered.add(identity)
        selected.append(dict(delivery_item(card), lesson_sha256=checksum, similarity=similarity, components=components))
        if len(selected) == 3:
            break
    return selected
