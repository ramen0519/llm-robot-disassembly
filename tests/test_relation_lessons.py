import copy
import unittest
from types import SimpleNamespace

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from caseplanner.relations import Geometry, compare, METHOD
from caseplanner.relation_lessons import make_lesson, retrieve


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
        def card(query):
            return ('hash',dict(failure=query,source_run='r',applies_when='when',strategy='try'))
        bank={k:card(q) for k in ('5','2','1','3')}
        for key,(_,c) in bank.items():
            c['strategy']='try '+key
        bank['5'][1]['strategy']='try 1'
        bank['0']=card(larger)
        self.assertEqual([h['case_id'] for h in retrieve(bank,q)],['1','2','3'])
        self.assertAlmostEqual(retrieve({'0':card(larger)},q)[0]['similarity'],score)
        self.assertEqual(len(retrieve({'1':bank['1'],'5':bank['5']},q)),1)
        self.assertFalse(retrieve(bank,None))

    def test_lesson_describes_cited_action_without_claiming_an_obstruction(self):
        g=fixture(); rep=failure(); q=g.failure(rep,{'A','B','C'})
        def step(p):
            return dict(part=p,attempt='try'+p,path_check='p'+p,stability_checks=['s'+p],additional_support=[])
        e=dict(id='case',run_id='run',node='n',target='A',representative=rep,state='resolved',
               chain=[step('C'),step('B'),step('A')])
        guide=dict(evidence_refs=['failure','tryB','tryA'])
        card=make_lesson(e,guide,q,g)
        self.assertEqual(card['schema'],METHOD)
        self.assertEqual(card['focus_attempt'],'tryB')
        self.assertEqual([s['part_id'] for s in card['verified_recovery']],['C','B','A'])
        self.assertIsNone(card['confirmed_obstruction'])
        self.assertEqual(card['failure']['role'],'near_at_path_endpoint')
        self.assertIsNone(make_lesson(e,dict(evidence_refs=['failure','tryA']),q,g))
        bank={'x':('h',card)}
        original=retrieve(bank,q)[0]['similarity']
        changed=copy.deepcopy(card);changed['verified_recovery']=[]
        self.assertEqual(original,retrieve({'x':('different',changed)},q)[0]['similarity'])


class FrozenRelations(unittest.TestCase):
    def test_member_pin_reload_and_no_image_fallback(self):
        import json
        import sqlite3
        import tempfile
        from pathlib import Path
        from caseplanner import CASE_COLLECTION
        from caseplanner.io import digest,write
        from caseplanner.memory import Library
        from caseplanner.relation_lessons import entry, publish_supplement
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); domain='offline_contract'
            Library(root,domain=domain)
            cid='c'; p=root/cid; p.mkdir()
            bundle={'fixture_source':True}; bh=digest(bundle);write(p/'case.json',bundle)
            raw=dict(id=cid,family='train',run_id='source',stage='path',outcome='path_search_failed',
                     bundle_sha256=bh)
            with sqlite3.connect(str(root/'index.sqlite')) as db:
                db.execute('INSERT INTO cases VALUES (?,?,?)',(cid,'train',json.dumps(raw)))
            before=Library(root,domain=domain); write(root/'old_pin.json',before.snapshot())
            q=fixture().failure(failure(),{'A','B','C'})
            card=dict(schema=METHOD,case_id=cid,source_run='source',failure=q,
                      applies_when='observed situation',strategy='verified option')
            publish_supplement(root,domain,CASE_COLLECTION,{}, {cid:entry(bh,card)})
            live=Library(root,domain=domain)
            self.assertFalse(before.search_relations(q))
            self.assertFalse(Library(root,domain=domain,frozen_file=root/'old_pin.json').search_relations(q))
            self.assertFalse(Library(root,domain=domain,enabled=False).search_relations(q))
            self.assertFalse(Library(root,domain=domain,excluded={'train'}).search_relations(q))
            self.assertEqual(live.search_relations(q)[0]['case_id'],cid)
            write(root/'pin.json',live.snapshot())
            self.assertEqual(Library(root,domain=domain,frozen_file=root/'pin.json').relation_index,live.relation_index)
            bad=live.snapshot(); bad['relation_records']=[[cid,'bogus']]
            write(root/'bad.json',bad)
            with self.assertRaises(ValueError): Library(root,domain=domain,frozen_file=root/'bad.json')
            (p/'case.json').write_text('{}',encoding='utf8')
            with self.assertRaises(ValueError): Library(root,domain=domain)
