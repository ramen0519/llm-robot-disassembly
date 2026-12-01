"""Exercise the read-only hooks with native-shaped return types; physical verification is separate."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    np=None


@unittest.skipIf(np is None, 'physics worker dependencies')
class LivePhysics(unittest.TestCase):
    def test_real_return_shapes_and_original_exception_are_preserved(self):
        from caseplanner.live_view import Capture
        class Sim:
            def get_body_E0j(self, body):
                return np.eye(4)
        class PathPlanner:
            sim=Sim()
            part_move='2'
            parts_fix=['0','1']
            def get_state(self):
                return 'state'
            def check_success(self, action, return_path=False):
                self.get_state()
                return (False,[]) if return_path else False
        class Checker:
            def update_sim(self,sim,free,fixed):
                self.sim=sim
                self.parts_move,self.parts_fix=free,fixed
                self.dist_his_map={p:[0.] for p in free}
                self.n_step=0
            def update_status(self):
                self.n_step+=1
                for p in self.parts_move:
                    self.dist_his_map[p].append(.2)
        class Stability:
            sim=Sim()
            parts_fix,parts_move=['0'],['1']
            def check_success(self, outcome):
                c=Checker()
                c.update_sim(self.sim,self.parts_move,self.parts_fix)
                if isinstance(outcome,Exception):
                    raise outcome
                if outcome != (False,['1']):
                    for _ in range(16):
                        c.update_status()
                return outcome
        ph=SimpleNamespace(MultiPartPathPlanner=PathPlanner,MultiPartStabilityPlanner=Stability,StabilityChecker=Checker)
        rows=[]
        preview=Capture(SimpleNamespace(submit=rows.append))
        original=PathPlanner.get_state
        with ExitStack() as stack:
            preview.attach(ph,stack)
            self.assertIs(PathPlanner().check_success([0,0,1]),False)
            self.assertEqual(PathPlanner().check_success([0,0,1],True),(False,[]))
            retry=(False,['1'])
            self.assertIs(Stability().check_success(retry),retry)
            self.assertEqual(rows[-1]['reported'],['1'])
            self.assertEqual(rows[-1]['status'],'not_passed')
            self.assertEqual(rows[-1]['sample'],0)
            timeout=(False,None)
            self.assertIs(Stability().check_success(timeout),timeout)
            self.assertEqual(rows[-1]['status'],'timeout')
            self.assertEqual(rows[-1]['displacement_mm'],2)
            self.assertEqual(rows[-1]['fixed'],['0'])
            self.assertNotIn('2',rows[-1]['poses'])
            error=RuntimeError('original checker')
            with self.assertRaises(RuntimeError) as raised:
                Stability().check_success(error)
            self.assertIs(raised.exception,error)
            self.assertEqual(rows[-1]['status'],'interrupted')
            self.assertIsNone(preview.active)
        self.assertIs(PathPlanner.get_state,original)

    def test_snapshot_is_detached_and_in_millimetres(self):
        from caseplanner.live_view import Capture
        world=np.eye(4)
        sim=SimpleNamespace(get_body_E0j=lambda body:world)
        planner=SimpleNamespace(sim=sim,part_move='3',parts_fix=['0'])
        rows=[]
        preview=Capture(SimpleNamespace(submit=rows.append))
        preview.active=preview.begin(planner,'path',[1,0,0])
        preview.sample(planner)
        world[0,3]=1.25
        preview.sample(planner,'pass')
        self.assertEqual(rows[0]['poses']['3'][0,3],0.)
        self.assertEqual(rows[1]['displacement_mm'],12.5)
        self.assertEqual(rows[1]['poses']['0'][0,3],0.)
        preview.writer=SimpleNamespace(submit=lambda row: (_ for _ in ()).throw(OSError('display only')))
        preview.sample(planner,'pass')
