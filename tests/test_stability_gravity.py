"""Verify upstream gravity, explicit Earth gravity and profile isolation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

from caseplanner.gravity import (EARTH_GRAVITY_CM_S2, GravityError, earth_research_physics,
                                 measured_earth_gravity, measured_gravity, stability_gravity)
from tools.run_disassembly import parser


class StabilityGravityTest(unittest.TestCase):
    def setUp(self):
        self.unit = 'cm-g'
        self.assembly_args = ('assembly', ['0'], ['1'])
        def build(assembly, fixed, free, gravity=True, **kwargs):
            option = '-9.8' if gravity else '1e-12'
            return (f'<redmax><option unit="{self.unit}" gravity="0 0 {option}" timestep="0.001"/>'
                    '<ground pos="0 0 0"/><contact/></redmax>')
        self.original = build
        self.physics = SimpleNamespace(get_stability_sim_string=build, get_path_sim_string=object())
        package = ModuleType('plan_sequence')
        package.physics_planner = self.physics
        modules = patch.dict(sys.modules, {'plan_sequence':package})
        modules.start()
        self.addCleanup(modules.stop)

    def test_default_matches_upstream_and_earth_is_explicit(self):
        args = ['--input', 'model', '--run', 'out']
        self.assertEqual(parser().parse_args(args).stability_gravity, 'asap')
        self.assertEqual(parser().parse_args(args + ['--stability-gravity', 'earth']).stability_gravity, 'earth')
        from contextlib import redirect_stderr
        from io import StringIO
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(args + ['--stability-gravity', 'invalid'])
        with stability_gravity():
            self.assertEqual(self.physics.get_stability_sim_string(*self.assembly_args),
                             self.original(*self.assembly_args))
        with self.assertRaises(GravityError):
            measured_gravity(SimpleNamespace(options=SimpleNamespace(gravity=(0,0,-980.665))), 'asap')

    def test_asap_and_earth_cannot_share_a_library_or_frozen_index(self):
        from caseplanner.memory import Library, case_domain
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            earth = Library(root/'old', domain=case_domain('redmax', 'earth'))
            native = case_domain('redmax', 'asap')
            with self.assertRaises(ValueError):
                Library(root/'old', domain=native)
            frozen = root/'frozen.json'
            frozen.write_text(json.dumps(earth.snapshot()))
            with self.assertRaises(ValueError):
                Library(root/'new', domain=native, frozen_file=frozen)

    def test_earth_changes_only_gravity_in_loaded_stability_scene(self):
        baseline = ET.fromstring(self.original(*self.assembly_args))
        with stability_gravity('earth'):
            root = ET.fromstring(self.physics.get_stability_sim_string(*self.assembly_args))
        self.assertEqual([float(i) for i in root.find('option').get('gravity').split()],[0,0,EARTH_GRAVITY_CM_S2])
        root.find('option').set('gravity', baseline.find('option').get('gravity'))
        self.assertEqual(ET.tostring(root), ET.tostring(baseline))
        self.assertIs(self.physics.get_stability_sim_string, self.original)

    def test_force_free_path_and_default_profile_are_unchanged(self):
        path = self.physics.get_path_sim_string
        with stability_gravity('earth'):
            self.assertIs(self.physics.get_path_sim_string,path)
            self.assertEqual(self.physics.get_stability_sim_string(*self.assembly_args,False),
                             self.original(*self.assembly_args,False))
        with self.assertRaises(GravityError), stability_gravity('unknown'):
            self.fail('invalid gravity option accepted')

    def test_actual_engine_gravity_rejects_native_sign_magnitude_and_nan(self):
        for wrong in ((0, 0, -9.8), (0, 0, 980.665), (1, 0, -980.665), (0, 0, float('nan')), (0, 0)):
            with self.subTest(vector=wrong), self.assertRaises(ValueError):
                measured_earth_gravity(SimpleNamespace(options=SimpleNamespace(gravity=wrong)))
        self.assertEqual(measured_earth_gravity(SimpleNamespace(options=SimpleNamespace(
            gravity=(0, 0, -980.665)))), [0., 0., -980.665])

    def test_preflight_blocks_wrong_engine_gravity_before_entering_planning(self):
        fake = SimpleNamespace(Simulation=lambda *unused: SimpleNamespace(
            options=SimpleNamespace(gravity=(0,0,-9.8))))
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {'redmax_py':fake}):
            out = Path(folder)
            with self.assertRaises(GravityError), earth_research_physics('',out):
                self.fail('planning started under weak gravity')
            proof = json.loads((out/'gravity_preflight.json').read_text())
            self.assertEqual((proof['status'],proof['measured']), ('FAIL',[0,0,-9.8]))

    def test_native_planner_cannot_swallow_a_bad_loaded_scene(self):
        fake = SimpleNamespace(Simulation=lambda *unused: SimpleNamespace(
            options=SimpleNamespace(gravity=(0,0,EARTH_GRAVITY_CM_S2))))
        class WrongScene:
            def __init__(self):
                self.parts_fix, self.parts_move = ['0'], ['1']
                self.sim = SimpleNamespace(options=SimpleNamespace(gravity=(0,0,-9.8)))
        self.physics.MultiPartStabilityPlanner = WrongScene
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {'redmax_py':fake}):
            out = Path(folder)
            with self.assertRaises(GravityError), earth_research_physics('',out):
                try:
                    WrongScene()
                except ValueError:
                    pass  # Mirrors the official DFS exception boundary.
            self.assertTrue((out/'gravity_error.json').exists())

    def test_inconsistent_units_fail_without_leaving_a_global_patch(self):
        self.unit = 'm-kg'
        with self.assertRaisesRegex(ValueError,'cm-g'):
            with stability_gravity('earth'):
                self.physics.get_stability_sim_string(*self.assembly_args)
        self.assertIs(self.physics.get_stability_sim_string,self.original)