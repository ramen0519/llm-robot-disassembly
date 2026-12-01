import copy
import unittest
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from caseplanner.relations import Geometry, compare, METHOD
from caseplanner.io import digest, write, sha
from caseplanner.relation_lessons import DELIVERY, LEGACY_SUPPLEMENT, entry, make_lesson, retrieve, required_checks, check_file


def fixture(ids=('A','B','C'), rotate=None, offset=(0,0,0)):
    rotation=np.eye(3) if rotate is None else rotate
    centers=[(0,0,0),(1.5,0,0),(0,3,0)]
    meshes={}; transform={}; parts=[]
    for key,dims,center in zip(ids,[(3,.6,.3),(.6,2,.1),(1,1,1)],centers):
        mesh=trimesh.creation.box(extents=dims)
        meshes[key]=(np.asarray(mesh.vertices),np.asarray(mesh.faces))
        t=np.eye(4);t[:3,:3]=rotation;t[:3,3]=rotation@np.asarray(center)+offset
        transform[key]=t
        world=(mesh.vertices@rotation.T+t[:3,3])*10.
        parts.append(dict(part_id=key,bbox_size_mm=np.ptp(world,axis=0).tolist()))
    scene=SimpleNamespace(meshes=meshes,assembled=transform,geom={'parts':parts})
    distances=[dict(parts=[ids[0],ids[1]],min_mesh_surface_distance_mm=0.),
               dict(parts=[ids[0],ids[2]],min_mesh_surface_distance_mm=10.)]
    return Geometry(scene,distances)


def failure(target='A', ids=('B',), stage='path', outcome=None):
    return dict(target_part=target,stage=stage,outcome=outcome or ('path_search_failed' if stage=='path'
                else 'stability_failed'),related=list(ids),evidence={'returned_part_ids':list(ids)},check_id='f')



def recovery_sample(cid='case', when='서로 다른 형상이 근처에 있을 때.', strategy='중간 제거 기록을 확인한다.'):
    g = fixture()
    rep = failure()
    present = ['A','B','C','D']
    q = g.failure(rep, set(present))
    facts = {'failure': {'check': rep['check_id']}}
    chain = []
    for i, part in enumerate(('C','B','A'), 1):
        after = [p for p in present if p != part]
        step = dict(part=part, attempt='try'+part, path_check='p'+part, stability_checks=['s'+part],
                    additional_support=[], parent_uid='n'+str(i-1), child_uid='n'+str(i),
                    before=present, after=after, physics_pass=True, accepted=True, attempt_index=i+1)
        facts[step['attempt']] = dict(part=part, path=step['path_check'], stability=step['stability_checks'],
                                      accepted=True, before=present, after=after)
        chain.append(step)
        present = after
    event = dict(id=cid, run_id='source_'+cid, node='n0', target='A', representative=rep, state='resolved',
                 chain=chain, failure_attempt_index=1, guidance_provider='offline_responses_double')
    guide = dict(decision='create', applies_when=when, strategy=strategy,
                 evidence_refs=['failure','tryC','tryB','tryA'], skip_reason=None)
    return event, guide, facts, make_lesson(event,guide,q,g,facts)


def write_check_fixtures(folder, event):
    checks = {}
    for key, part, stage, passed, attempt, outcome in required_checks(event):
        name = check_file(key)
        write(folder/name,dict(id=key,target=part,stage=stage,passed=passed,attempt=attempt,outcome=outcome or 'pass'))
        checks[name] = sha(folder/name)
    return checks


def original_bundle(event, guide, facts):
    from caseplanner import CASE_COLLECTION
    return dict(event=event, guidance=guide, facts=facts, domain='offline_contract', collection=CASE_COLLECTION,
                family='train', source_run=event['run_id'])


def legacy_card(card):
    obj = {k:copy.deepcopy(v) for k,v in card.items() if k not in ('delivery_format','present_at_failure','astra_guidance')}
    obj.update(applies_when='고정된 상황 템플릿',strategy='고정된 전략 템플릿',focus_attempt='tryC',
               evidence_refs=list(card['astra_guidance']['evidence_refs']),wording_source='legacy template')
    return obj


class RelationSearch(unittest.TestCase):
    def test_rigid_rotation_translation_renumbering(self):
        geom=fixture(); first=geom.failure(failure(),{'A','B','C'})
        rotation=Rotation.from_euler('xyz',[.43,.81,-.75]).as_matrix()
        other=fixture(('Z','8','19'),rotation,(4,-7,12))
        second=other.failure(failure('Z',['8']),{'Z','8','19'})
        self.assertFalse(np.allclose(first['target']['bbox_xyz_mm'], second['target']['bbox_xyz_mm']))
        self.assertAlmostEqual(compare(first,second)[0],1.,places=10)
        self.assertEqual([round(v,8) if v is not None else None for v in first['neighbours'][0]['axis_alignment']],
                         [round(v,8) if v is not None else None for v in second['neighbours'][0]['axis_alignment']])

    def test_geometry_distinguishes_side_from_tip_and_ignores_symmetric_axes(self):
        g=fixture()
        first=g.failure(failure(),{'A','B','C'})
        side=fixture()
        side.scene.assembled['B'][:3,3]=[0,1.5,0]
        second=side.failure(failure(),{'A','B','C'})
        self.assertLess(compare(first,second)[1]['initial_layout'],.96)
        self.assertTrue(all(a is None for a in g.frame('C')[1]))

    def test_only_observed_roles_and_exact_failure_are_eligible(self):
        g=fixture(); present={'A','B','C'}
        path=g.failure(failure(),present)
        obs=failure(stage='stability'); obs['related']=['B','C']
        stable=g.failure(obs,present)
        self.assertEqual([r['part']['part_id'] for r in stable['neighbours']],['B'])
        self.assertIsNone(compare(path,stable))
        self.assertIsNone(compare(path,g.failure(failure(outcome='timeout'),present)))
        self.assertIsNone(g.failure(failure(ids=[]),present))
        self.assertIsNone(g.failure(failure(ids=['C']),{'A','B'}))
        self.assertIsNone(g.failure(dict(obs,evidence=None),present))
        self.assertIsNone(g.failure(dict(obs,outcome='unknown'),present))
        self.assertIsNone(g.failure(dict(failure(),endpoint_neighbour_ids=[]),present))

    def test_one_to_one_partial_coverage_and_top_three(self):
        g=fixture(); present={'A','B','C'}
        q=g.failure(failure(),present)
        larger=g.failure(failure(ids=['B','C']),present)
        score,parts=compare(q,larger)
        self.assertAlmostEqual(parts['neighbour_shape'],.5)
        self.assertAlmostEqual(parts['initial_layout'],.5)
        self.assertEqual(parts['target_shape'],1.)
        _,_,_,sample = recovery_sample()
        def card(query):
            return 'hash', dict(copy.deepcopy(sample), failure=query)
        bank={k:card(q) for k in ('5','2','1','3')}
        for key,(_,c) in bank.items():
            c['case_id']=key
            c['astra_guidance']['strategy']='try '+key
        bank['5'][1]['astra_guidance']['strategy']='try 1'
        bank['0']=card(larger)
        bank['0'][1]['case_id']='0'
        self.assertEqual([h['case_id'] for h in retrieve(bank,q)],['1','2','3'])
        self.assertAlmostEqual(retrieve({'0':card(larger)},q)[0]['similarity'],score)
        self.assertEqual(len(retrieve({'1':bank['1'],'5':bank['5']},q)),1)
        self.assertFalse(retrieve(bank,None))

    def test_lesson_preserves_cited_actions_without_claiming_an_obstruction(self):
        event, guide, facts, card = recovery_sample()
        self.assertEqual(card['schema'], METHOD)
        self.assertEqual(card['delivery_format'], DELIVERY)
        self.assertEqual(card['astra_guidance']['evidence_refs'], ['failure','tryC','tryB','tryA'])
        self.assertEqual([s['part_id'] for s in card['verified_recovery']], ['C','B','A'])
        self.assertIsNone(card['confirmed_obstruction'])
        self.assertEqual(card['failure']['role'],'near_at_path_endpoint')
        self.assertIsNone(make_lesson(event, dict(guide,evidence_refs=['failure','tryA']),card['failure'],fixture(),facts))
        original = retrieve({'case':('h',card)}, card['failure'])[0]
        self.assertEqual(original['past_observation']['target_pass']['path_check'],'pA')
        changed = copy.deepcopy(card)
        changed['astra_guidance']['strategy'] += ' 다른 제안.'
        other = retrieve({'case':('different',changed)}, card['failure'])[0]
        self.assertEqual((original['similarity'],original['components']),(other['similarity'],other['components']))
        self.assertEqual(original['past_observation'], other['past_observation'])


class FrozenRelations(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        from caseplanner.memory import Library
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)/'library'
        self.store = Library(self.root,domain='offline_contract')
        self.source = Path(self.temp.name)/'record'
        (self.source/'input').mkdir(parents=True)
        write(self.source/'input/surface_distances.json',[])
        self.legacy = {}

    def archive(self,cid,kind,when,strategy):
        import json
        import sqlite3
        from caseplanner import CASE_COLLECTION
        e,g,f,card = recovery_sample(cid,when,strategy)
        if kind=='new':
            write_check_fixtures(self.source,e)
            self.store.register(e,g,f,'train',self.source,None,card)
        else:
            archive=original_bundle(e,g,f)
            archive['raw_artifacts']=write_check_fixtures(self.root/cid/'evidence',e)
            measured=legacy_card(card)
            if kind=='legacy_native':
                archive['relation_lesson']=measured
            if kind=='no_text':
                archive.pop('guidance')
            raw=dict(id=cid, family='train', run_id=e['run_id'],stage='path', outcome='path_search_failed',
                     bundle_sha256=digest(archive))
            if kind=='legacy_native':
                raw['relation_sha256']=digest(measured)
            else:
                self.legacy[cid]=entry(raw['bundle_sha256'],measured)
            write(self.root/cid/'case.json',archive)
            with sqlite3.connect(str(self.root/'index.sqlite')) as db:
                db.execute('INSERT INTO cases VALUES (?,?,?)',(cid,'train',json.dumps(raw)))
        return card

    def publish_legacy(self):
        from caseplanner import CASE_COLLECTION
        write(self.root/LEGACY_SUPPLEMENT, dict(schema=METHOD,domain='offline_contract',collection=CASE_COLLECTION,
              records_sha256=digest(self.legacy), records=self.legacy))

    def library(self, **opts):
        from caseplanner.memory import Library
        return Library(self.root,domain='offline_contract',**opts)

    def test_member_pin_reload_and_no_image_fallback(self):
        before=self.library()
        write(self.root/'empty_pin.json',before.snapshot())
        card=self.archive('c','legacy_derived','조건','전략')
        self.publish_legacy()
        query=card['failure']
        live=self.library()
        self.assertFalse(before.search_relations(query))
        self.assertFalse(self.library(frozen_file=self.root/'empty_pin.json').search_relations(query))
        self.assertFalse(self.library(enabled=False).search_relations(query))
        self.assertFalse(self.library(excluded={'train'}).search_relations(query))
        self.assertEqual(live.search_relations(query)[0]['case_id'],'c')
        pin=live.snapshot()
        write(self.root/'pin.json',pin)
        self.assertEqual(self.library(frozen_file=self.root/'pin.json').relation_index,live.relation_index)
        self.assertEqual(self.library(enabled=False,frozen_file=self.root/'pin.json').search_relations(query),[])
        write(self.root/'bad.json',dict(pin,relation_records=[['c','bogus']]))
        with self.assertRaises(ValueError): self.library(frozen_file=self.root/'bad.json')
        prior=dict(pin);del prior['delivery_format']
        write(self.root/'old_semantics.json',prior)
        for enabled in (False,True):
            with self.assertRaisesRegex(ValueError,'incompatible lesson delivery'):
                self.library(frozen_file=self.root/'old_semantics.json',enabled=enabled)
        (self.root/'c'/'case.json').write_text('{}',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'integrity'):self.library()

    def test_all_source_versions_to_wire_and_budget(self):
        from pathlib import Path
        from test_astra_cases_v1 import CFG
        from caseplanner.astra import Astra,ModelError
        from PIL import Image
        import json
        # Source texts differ only in case, whitespace, composition or multi-line punctuation.
        texts = {'a': ('조건  \n「판」','  전략\n두 단계. '),
                 'b': ('조건 \n「판」','  전략\n두 단계. '),
                 'c': ('조건  \n「판」','  전략\n두 단계! ')}
        for (cid,(when,strategy)),kind in zip(texts.items(),('legacy_derived','legacy_native','new')):
            card=self.archive(cid,kind,when,strategy)
        self.archive('d','legacy_derived',*texts['a'])
        self.archive('x','no_text','unused','unused')
        self.publish_legacy()
        lib=self.library()
        self.assertEqual(lib.relation_exclusions,{'x':'missing_original_guidance'})
        self.assertEqual(lib.snapshot()['excluded_relation_count'],1)
        self.assertEqual(len(lib.relations),4)
        hits=lib.search_relations(card['failure'])
        self.assertEqual([h['case_id'] for h in hits],list(texts))
        self.assertEqual(len({h['similarity'] for h in hits}),1)
        self.assertTrue(all(h['components']==hits[0]['components'] for h in hits))
        self.assertTrue(all(h['past_observation']==hits[0]['past_observation'] for h in hits))
        run=Path(self.temp.name)/'api'
        (run/'input').mkdir(parents=True)
        for n in ('top.png','oblique.png'):Image.new('RGB',(4,4)).save(run/'input'/n)
        sent=[]
        def capture(body,endpoint,timeout):
            sent.append(json.loads(json.dumps(body)))
            q=json.loads(body['input'][0]['content'][0]['text'])
            reply=dict(request_id=q['request_id'],state_id=q['state']['state_id'],ranking=q['valid_candidates'],applied_case_ids=[])
            return dict(id='resp'+str(len(sent)),status='completed',usage=dict(input_tokens=100,output_tokens=30),
                        output=[dict(type='message',content=[dict(type='output_text',text=json.dumps(reply))])])
        state=dict(state_id='now',remaining_parts=['current1','current2'])
        geom=dict(assembly_id='eval',coordinate_system={},parts=[],nearby_relations=[])
        model=Astra(run,geom,CFG,4,'3',1,transport=capture)
        model.rank(state,['current1','current2'],None,[])
        failed={'target_part':'current2','result':'path/path_search_failed'}
        model.rank(state,['current1'],failed,hits)
        body=sent[-1]
        self.assertEqual(body['previous_response_id'],'resp1')
        payload=json.loads(body['input'][0]['content'][0]['text'])
        self.assertEqual(payload['valid_candidates'],['current1'])
        self.assertEqual([v['case_id'] for v in payload['guidance']], list(texts))
        for v in payload['guidance']:
            cid=v['case_id']
            self.assertEqual(v['source_run'],'source_'+cid)
            self.assertEqual(v['delivery_format'],DELIVERY)
            self.assertEqual((v['astra_guidance']['applies_when'],v['astra_guidance']['strategy']),texts[cid])
            self.assertEqual(v['astra_guidance']['evidence_refs'],['failure','tryC','tryB','tryA'])
            evidence=v['past_observation']
            self.assertEqual([s['part_id'] for s in evidence['accepted_removals']],['C','B','A'])
            self.assertEqual([s['attempt'] for s in evidence['accepted_removals']],['tryC','tryB','tryA'])
            self.assertIn('initial_cad',evidence['accepted_removals'][0])
            self.assertEqual(evidence['present_at_failure'],['A','B','C','D'])
            self.assertEqual(evidence['target_pass']['stability_checks'],['sA'])
        self.assertNotIn('고정된 전략 템플릿',str(payload))
        ledger=[json.loads(l) for l in (run/'api.jsonl').read_text().splitlines()]
        bound=[r['context_bound'] for r in ledger if r['kind']=='dispatch'][-1]
        for cfg,money in ((dict(CFG,max_request_context_tokens=bound-1),'3'),(CFG,'0.060')):
            blocked=Astra(run,geom,cfg,2,money,1,transport=capture)
            blocked.previous,blocked.context='resp1',1154
            with self.assertRaisesRegex(ModelError,'limit before dispatch'):
                blocked.rank(state,['current1'],failed,hits)
            self.assertEqual(len(sent),2)

    def test_session_learn_uses_author_response_and_next_session_freeze(self):
        import json
        from test_astra_cases_v1 import CFG
        from caseplanner.astra import Astra
        from caseplanner.run import Session
        geom=fixture()
        geom.scene.geom['nearby_relations']=[]
        e,g,_,_=recovery_sample('resolved')
        args=SimpleNamespace(run=self.source,vision=self.source,mode='astra',family='train',evaluation=False,
                             no_guidance_generation=False,seconds=30,max_grippers=3,max_poses=2,base=None)
        calls=[]
        def author(body,endpoint,timeout):
            calls.append(json.loads(body['input'][0]['content']))
            self.assertTrue(calls[-1]['accepted_chain_verified'])
            return dict(id='offline_author',status='completed',usage=dict(input_tokens=100,output_tokens=20),
                        output=[dict(type='message',content=[dict(type='output_text',text=json.dumps(g))])])
        model=Astra(self.source,geom.scene.geom,CFG,1,'1',1,transport=author)
        session=Session(args,geom.scene,None,model,self.store,'fixture-settings')
        session.relation_geometry=geom
        write_check_fixtures(self.source,e)
        session.learn(e)
        self.assertEqual(len(calls),1)
        self.assertEqual(session.registrations[0].get('case_id'),'resolved',session.registrations)
        query=geom.failure(e['representative'],e['chain'][0]['before'])
        self.assertFalse(session.library.search_relations(query))
        hit=self.library().search_relations(query)[0]
        self.assertEqual(hit['astra_guidance']['strategy'],g['strategy'])
        self.assertEqual([r['attempt'] for r in hit['past_observation']['accepted_removals']],['tryC','tryB','tryA'])

    def test_v2_sidecar_integrity_and_origin_are_checked(self):
        import json
        from caseplanner import CASE_COLLECTION
        from caseplanner.relation_lessons import SUPPLEMENT, publish_supplement
        card=self.archive('k','legacy_native','condition','strategy')
        original=(self.root/'k'/'case.json').read_bytes()
        bundle=json.loads(original)
        row=entry(digest(bundle),card)
        publish_supplement(self.root,'offline_contract',CASE_COLLECTION,{}, {'k':row})
        self.assertEqual(self.library().search_relations(card['failure'])[0]['astra_guidance'],card['astra_guidance'])
        path=self.root/SUPPLEMENT
        data=json.loads(path.read_bytes())
        data['records']['k']['lesson']['astra_guidance']['strategy']='rewritten'
        path.write_text(json.dumps(data),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'integrity'): self.library()
        # Even a self-consistent hash of altered prose cannot replace the authenticated original.
        data['records']['k']=entry(digest(bundle),data['records']['k']['lesson'])
        data['records_sha256']=digest(data['records'])
        path.write_text(json.dumps(data),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'differs'): self.library()
        self.assertEqual((self.root/'k'/'case.json').read_bytes(),original)

    def test_absent_detector_is_counted_and_a_pinned_loss_is_detected(self):
        card=self.archive('k','legacy_derived','condition','strategy')
        self.publish_legacy()
        lib=self.library()
        write(self.root/'pin.json',lib.snapshot())
        (self.root/'k'/'evidence'/'checks'/'pA.json').unlink()
        updated=self.library()
        self.assertEqual(updated.relation_exclusions,{'k':'missing_archived_check_file'})
        from tools.convert_relation_lessons import convert
        with self.assertRaisesRegex(ValueError,'missing_archived_check_file'):
            convert(updated.frozen[0], self.root)
        self.assertEqual(updated.search_relations(card['failure']),[])
        with self.assertRaisesRegex(ValueError,'pinned relational lesson missing'):
            self.library(frozen_file=self.root/'pin.json')

    def test_different_cited_source_keys_do_not_collapse_or_modify_similarity(self):
        _,_,_,one=recovery_sample('a')
        two=copy.deepcopy(one)
        two['case_id']='b'
        two['astra_guidance']['evidence_refs']=['failure','tryB','tryA']
        hits=retrieve({'a':('ha',one),'b':('hb',two)},one['failure'])
        self.assertEqual([h['case_id'] for h in hits],['a','b'])
        self.assertEqual(hits[0]['components'],hits[1]['components'])

    def test_membership_manifest_requires_explicit_offline_conversion(self):
        from caseplanner.relation_lessons import MEMBERSHIP
        pin=self.store.snapshot()
        base={k:pin[k] for k in ('collection','domain','index','case_ids','records')}
        write(self.root/'membership.json',dict(base,snapshot_type=MEMBERSHIP))
        with self.assertRaisesRegex(ValueError,'membership-only'):
            self.library(frozen_file=self.root/'membership.json')
        self.assertEqual(self.library(frozen_file=self.root/'membership.json',allow_source_membership=True).relations,{})

    def test_invalid_or_unresolved_cases_never_register(self):
        e,g,f,card=recovery_sample()
        for event,guide in [(dict(e,state='open'),g),(e,dict(g,evidence_refs=['failure','invented','tryA'])),
                            (e,dict(g,evidence_refs=['failure','tryA'])),(e,dict(g,evidence_refs=['tryB','tryA'])),
                            (e,dict(g,strategy='x'*701))]:
            with self.assertRaises(ValueError):
                self.store.register(event,guide,f,'train',self.source,None,card)
        changed=copy.deepcopy(card);changed['astra_guidance']['strategy']='changed'
        with self.assertRaisesRegex(ValueError,'differs'):
            self.store.register(e,g,f,'train',self.source,None,changed)
        self.assertEqual(self.library().frozen,[])
