import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from caseplanner.geometry import prepare,native_domains
from caseplanner.intake import IntakeError, source_identity
from caseplanner.io import read
from caseplanner.memory import Library


class CommonCadInput(unittest.TestCase):
    def multi_obj(self,folder):
        mesh=trimesh.creation.box(extents=(2,3,4))
        source=folder/'dupe.OBJ'
        with source.open('w') as f:
            for offset in (0,12):
                f.write('o same_name\n')
                for p in mesh.vertices+np.array([offset,0,0]): f.write('v %g %g %g\n'%tuple(p))
                for face in mesh.faces: f.write('f '+' '.join('%d//1'%(i-len(mesh.vertices)) for i in face)+'\n')
        return source

    def test_obj_occurrences_global_negative_indices_and_common_units(self):
        with tempfile.TemporaryDirectory() as root:
            r=Path(root);source=self.multi_obj(r);out=r/'out'
            geom=prepare(source,out,'cad')
            self.assertEqual([p['cad_name'] for p in geom['parts']],['same_name','same_name'])
            self.assertEqual([p['bbox_center_mm'][0] for p in geom['parts']],[0,12])
            self.assertEqual(geom['cad_intake']['unit_assumption'],'unitless OBJ interpreted as mm')
            mapping=read(out/'part_mapping.json')
            self.assertEqual([p['occurrence_path'] for p in mapping.values()],['object/0','object/1'])
            self.assertEqual(read(out/'surface_distances.json')[0]['min_mesh_surface_distance_mm'],10)

    def test_obj_budget_and_missing_part_boundary(self):
        with tempfile.TemporaryDirectory() as root:
            r=Path(root); f=self.multi_obj(r)
            with self.assertRaises(IntakeError) as issue: prepare(f,r/'budget','cad',max_parts=1)
            self.assertEqual(issue.exception.category,'scale_budget')
            f.write_text(f.read_text().replace('o same_name','g cosmetic'))
            with self.assertRaises(IntakeError) as issue: prepare(f,r/'blocked','cad')
            self.assertEqual(issue.exception.category,'missing_boundaries')

    def test_folder_placement_is_preserved_or_reported(self):
        with tempfile.TemporaryDirectory() as root:
            r=Path(root); src=r/'obj';src.mkdir()
            mesh=trimesh.creation.box()
            mesh.export(str(src/'a.OBJ'));mesh.export(str(src/'b.obj'))
            with self.assertRaises(IntakeError) as issue:prepare(src,r/'unknown','cad')
            self.assertEqual(issue.exception.category,'missing_placement')
            mesh.apply_translation([2,0,0]);mesh.export(str(src/'b.obj'))
            g=prepare(src,r/'ok','cad')
            self.assertEqual([p['bbox_center_mm'][0] for p in g['parts']],[0,2])

    def test_two_touching_solids_keep_separate_surface_indices(self):
        box=trimesh.creation.box()
        left=box.triangles.reshape(-1,3)
        points=np.concatenate((left,left+[1,0,0]))
        faces=np.arange(len(points)).reshape(-1,3)
        v,f,a=native_domains(points,faces,[[0,12],[12,24]])
        self.assertTrue(a['watertight'])
        self.assertEqual(a['domains'],2)
        np.testing.assert_allclose(v[f],points[faces])

    def test_derived_source_identity_binds_parent_occurrence_and_selected_ids(self):
        from caseplanner.io import digest
        files = {'assembly.step': 'parent'}
        def identity(root, parts):
            return source_identity(files, 'repeated-module', 'parent', root, parts)
        self.assertEqual(source_identity(files, 'whole', None, None, ['0']), digest(files))
        self.assertEqual(identity('/1', ['2','0']), identity('/1', ['0','2']))
        self.assertNotEqual(identity('/1', ['0','2']), identity('/2', ['0','2']))
        self.assertNotEqual(identity('/1', ['0','2']), identity('/1', ['0']))
        with self.assertRaisesRegex(ValueError, 'derived CAD'):
            source_identity(files, 'repeated-module', 'different', '/1', ['0'])

    def test_spoofed_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            r=Path(root); f=self.multi_obj(r)
            f.with_name(f.name+'.provenance.json').write_text(json.dumps({'download_sha256':'wrong'}))
            with self.assertRaisesRegex(IntakeError,'provenance hash'):prepare(f,r/'out','cad')

    def test_parent_hash_excluded_even_under_a_different_family(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as root:
            r=Path(root); lib=Library(r)
            with sqlite3.connect(str(r/'index.sqlite')) as db:
                for i,parent in enumerate(('same','other')):
                    cid=str(i)
                    row=dict(id=cid,family='renamed',parent_sha256=parent,bundle_sha256=cid)
                    db.execute('INSERT INTO cases VALUES (?,?,?)',(cid,'renamed',json.dumps(row)))
            self.assertEqual([c['id'] for c in Library(r,excluded_source='same').frozen],['1'])
