"""Run with the same OCCT interpreter as the STEP import worker."""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'.runtime'/'ocp')]
try:
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from caseplanner.step_cylinder import exact_cylinder
except ModuleNotFoundError as exc:
    if exc.name != 'OCP':
        raise
    raise unittest.SkipTest('requires the actual STEP import environment')


class StepCylinders(unittest.TestCase):
    def test_tilted_translated_endpoints(self):
        axis = gp_Dir(1,2,-3)
        point = gp_Pnt(13.,-4.,7.)
        solid = BRepPrimAPI_MakeCylinder(gp_Ax2(point,axis),4.5,17).Shape()
        saved = exact_cylinder(solid)
        self.assertAlmostEqual(saved['radius_mm'],4.5)
        expect = [point.Coord(), tuple(x+17*d for x,d in zip(point.Coord(),axis.Coord()))]
        for endpoint in expect:
            self.assertLess(min(math.dist(endpoint, p) for p in saved['endpoints_local_mm']),1e-8)

    def test_hollow_screw_hole_and_half_round_stay_mesh(self):
        cylinder = BRepPrimAPI_MakeCylinder(5,10).Shape()
        ring = BRepAlgoAPI_Cut(cylinder,BRepPrimAPI_MakeCylinder(3,10).Shape()).Shape()
        partial = BRepPrimAPI_MakeCylinder(5,10,math.pi).Shape()
        block = BRepPrimAPI_MakeBox(20,20,10).Shape()
        for shape in [ring,partial,block]:
            with self.subTest(shape=shape):
                self.assertIsNone(exact_cylinder(shape))

    def test_multi_body_wrapper_is_not_one_cylinder(self):
        builder,group = BRep_Builder(),TopoDS_Compound()
        builder.MakeCompound(group)
        cylinder = BRepPrimAPI_MakeCylinder(5,10).Shape()
        builder.Add(group,cylinder)
        self.assertIsNotNone(exact_cylinder(group))
        builder.Add(group,BRepPrimAPI_MakeBox(2,2,2).Shape())
        self.assertIsNone(exact_cylinder(group))
