import unittest
try:
    import networkx as nx
    import numpy as np
    import trimesh
    from caseplanner.geometry import native_surface
except ModuleNotFoundError as exc:
    raise unittest.SkipTest('The native WSL geometry environment is required') from exc
from tools.run_asap_earth import chain_summary


class NativeInputsAndReporting(unittest.TestCase):
    def setUp(self):
        self.mesh = trimesh.creation.box()
        self.points = self.mesh.triangles.reshape(-1,3).copy()
        self.faces = np.arange(len(self.points)).reshape(-1,3)

    def test_closed_geometry_keeps_original_arrays(self):
        points,faces,audit=native_surface(self.mesh.vertices,self.mesh.faces)
        self.assertEqual(audit['indexing'],'original')
        self.assertIs(points,self.mesh.vertices)
        self.assertIs(faces,self.mesh.faces)

    def test_repeated_vertices_keep_all_triangle_positions(self):
        points,faces,audit=native_surface(self.points,self.faces)
        self.assertTrue(audit['watertight'])
        self.assertEqual(audit['indexing'],'identical_coordinates')
        np.testing.assert_array_equal(self.points[self.faces],points[faces])

    def test_roundoff_is_limited(self):
        self.points[0,0]+=2e-15
        points,faces,audit=native_surface(self.points,self.faces)
        self.assertTrue(audit['watertight'])
        self.assertLess(audit['max_vertex_change_mm'],1e-13)
        np.testing.assert_allclose(self.points[self.faces],points[faces],atol=1e-13,rtol=0)

    def test_actual_gap_stays_open(self):
        self.points[0,0]+=.001
        _,_,audit=native_surface(self.points,self.faces)
        self.assertFalse(audit['watertight'])
        _,_,audit=native_surface(self.mesh.vertices,self.mesh.faces[:-1])
        self.assertFalse(audit['watertight'])

    def test_only_connected_passes_count_and_native_complete_order_wins(self):
        tree=nx.DiGraph()
        root=('0','1','2','3')
        def edge(a,b,part,passed,holds):
            tree.add_edge(a,b,sim_info={'part_move':part,'feasible':passed,'parts_fix':holds})
        edge(root,('0','1','2'),'3',True,['1'])
        edge(root,('0','1','3'),'2',True,[])
        edge(('0','1','2'),('0','1'),'2',True,[])
        edge(('0','1','3'),('0','3'),'1',False,None)
        edge(('0','3'),('0',),'3',True,[])
        r=chain_summary(tree,{'success':False},root)
        self.assertEqual([s['part'] for s in r['chain']],['3','2'])
        self.assertEqual((r['status'],r['cumulative_additional_support']),('PARTIAL',1))
        edge(('0','1','3'),('0','3'),'1',True,[])
        r=chain_summary(tree,{'success':True,'sequence':['2','1','3']},root)
        self.assertEqual([s['part'] for s in r['chain']],['2','1','3'])
        self.assertEqual(r['cumulative_additional_support'],0)

if __name__=='__main__':
    unittest.main()
