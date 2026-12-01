"""Intact-check policy at the CLI/desktop boundary and in the official native worker."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from caseplanner.desktop_job import initial_stability_text, job_arguments
from caseplanner.initial_stability import assess, preflight_stop
from caseplanner.io import read
from tools.run_disassembly import main, parser

ROOT = Path(__file__).resolve().parents[1]
ASAP = Path('/opt/asap-research/ASAP')


class InitialContracts(unittest.TestCase):
    def test_preview_uses_same_fixed_part_as_search(self):
        with patch('caseplanner.desktop_job.source_details',
                   return_value=(Path('sample.step'), 'step', False)):
            for mode in ('prepare', 'gnn', 'astra'):
                form = dict(source='sample.step', mode=mode, base='0', minutes=1, attempts=3,
                            calls=1, usd='0.05', paid_consent=True)
                args = job_arguments(form)
                self.assertEqual(args[args.index('--base')+1], '0')
        choices = parser()._option_string_actions['--physics-backend'].choices
        self.assertEqual(choices, ['redmax'])

    def test_timeout_and_verifier_error_stop_before_planning(self):
        for status, expected in [('UNKNOWN',3), ('ERROR',2)]:
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temp:
                out = Path(temp)
                self.assertEqual(preflight_stop(out, {'status':status,'reason':'controlled'}), expected)
                result = read(out/'result.json')
                self.assertEqual(result['status'], 'NOT_RUN' if status=='UNKNOWN' else 'ERROR')
                self.assertEqual((result['api_calls'],result['accepted_removals']), (0,0))

    def test_ui_resolves_flagged_ids_and_handles_archived_inputs(self):
        record = dict(status='REJECTED',fixed_base=None,simulated_seconds=0,flagged_part_ids=['3'],
                      reason='initial_part_disconnected')
        text = initial_stability_text(record, {'3':'Washer'})
        self.assertIn('고정 부품 없음', text)
        self.assertIn('Washer (3)', text)
        self.assertIn('시작 시', text)
        self.assertIn('측정 기록 없음', initial_stability_text(None, {}))


@unittest.skipUnless(os.name=='posix' and ASAP.is_dir() and importlib.util.find_spec('redmax_py'),
                     'requires the native ASAP/RedMax environment')
class InitialNative(unittest.TestCase):
    def test_unsupported_contact_at_zero_steps_and_timeout(self):
        import trimesh
        from caseplanner.geometry import prepare
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/'cad'
            src.mkdir()
            for pid, x in (('0',0), ('1',20)):
                box = trimesh.creation.box(extents=(6,6,6))
                box.apply_translation([x, 0, 3])
                box.export(str(src/(pid+'.obj')))
            prepared = root/'prepared'
            prepare(src, prepared, 'separated_boxes', 'mm', True)
            for base, flagged in [(None, {'0','1'}), ('0', {'1'})]:
                record = assess(prepared, root/('out'+str(base)), ASAP, base, 'asap')
                self.assertEqual((record['status'],record['reason'],record['measured_steps']),
                                 ('REJECTED','initial_part_disconnected',0))
                self.assertEqual(set(record['flagged_part_ids']), flagged)
                self.assertEqual(record['additional_supports'], [])
                self.assertEqual(record['gravity_measured_cm_s2'], [0,0,-9.8])
            record = assess(prepared, root/'timeout', ASAP, None, 'asap', .001)
            self.assertEqual((record['status'],record['reason']), ('UNKNOWN','wall_time_limit'))
            self.assertIsNone(record['simulated_seconds'])

    def test_failed_or_unmeasured_preflight_sends_no_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, extra, expected in [
                    ('error', ['--asap-root', str(root/'missing_asap')], 'ERROR'),
                    ('timeout', ['--initial-stability-timeout','.001'], 'NOT_RUN')]:
                with self.subTest(name=name):
                    out = root/name
                    def forbidden(*args, **kwargs):
                        self.fail('ranking started without a measured initial condition')
                    code = main(['--mode','astra','--input',str(ROOT/'examples/desktop_demo/three_parts.step'),
                                 '--base','0','--run',str(out),'--store',str(root/'isolated_store'),
                                 '--max-calls','1','--max-usd','.01','--initial-contacts','off'] + extra,
                                test_transport=forbidden)
                    self.assertNotEqual(code,0)
                    result = read(out/'result.json')
                    self.assertEqual((result['status'],result['api_calls']), (expected,0))
                    self.assertFalse((out/'api.jsonl').exists())
                    self.assertEqual(result['initial_stability'], read(out/'input/initial_stability.json'))


if __name__ == '__main__':
    unittest.main()
