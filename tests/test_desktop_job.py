import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from caseplanner.desktop_job import DEMO, job_arguments, local_path, new_job, result_text, source_details


@unittest.skipUnless(os.name=='nt', 'Windows desktop adapter')
class DesktopContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('PLANNER_TEST_TMPDIR'))
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.form = dict(source=str(DEMO),mode='gnn',base='',unit='',placed=False,
                         minutes='3',attempts='16',calls='4',usd='1.00',paid_consent=False)

    def test_step_is_automatic_and_free(self):
        args = job_arguments(self.form)
        self.assertEqual(args[args.index('--mode')+1], 'gnn')
        for flag in ('--unit','--assembled-obj','--base','--max-usd','--max-calls'):
            self.assertNotIn(flag,args)

    def test_paid_only_with_consent_and_valid_caps(self):
        self.form['mode']='astra'
        with self.assertRaises(ValueError): job_arguments(self.form)
        self.form['paid_consent']=True
        self.assertIn('--max-calls',job_arguments(self.form))
        for bad in ('NaN','0','-1','Infinity','abc'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                job_arguments(dict(self.form,usd=bad))

    def test_obj_defaults_use_source_coordinates_and_manual_unit_is_optional(self):
        for n in (1,2):
            (self.data/(str(n)+'.obj')).touch()
        form=dict(self.form,source=str(self.data))
        self.assertNotIn('--unit',job_arguments(form))
        form['unit']='cm'
        self.assertIn('cm',job_arguments(form))
        self.assertIn('--assembled-obj',job_arguments(dict(form,placed=True)))
        (self.data/'config.json').write_text('{}')
        self.assertNotIn('--assembled-obj',job_arguments(form))
        single=self.data/'multi.OBJ'
        single.touch()
        self.assertEqual(source_details(single)[1],'obj_file')
        self.assertNotIn('--unit',job_arguments(dict(self.form,source=str(single))))

    def test_json_cannot_reference_external_mesh(self):
        file = self.data/'occurrences.json'
        file.write_text('{"unit":"mm","parts":[{"mesh":"../other.obj"}]}')
        with self.assertRaises(ValueError): source_details(file)

    def test_volume_rejected_before_any_lookup(self):
        with patch.object(Path,'lstat',side_effect=AssertionError('filesystem touched')):
            for value in ('E:/unavailable/anything.step',r'\\server\share\part.step','C:relative.step'):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    local_path(value)

    def test_fresh_jobs_keep_input_and_prior_files(self):
        a, b = (new_job(self.form,self.data/'results') for _ in range(2))
        self.assertNotEqual(a,b)
        self.assertEqual((a/'request.json').read_bytes(),(b/'request.json').read_bytes())

    def test_partial_status_and_unknown_support(self):
        title, text = result_text(dict(status='PARTIAL',accepted_removals=1,required_removals=3,
            chain=[dict(part='1')],remaining=['0','2','3'],max_additional_support=0,
            cumulative_additional_support=0,stop='timeout'),{'1':'Cover'})
        self.assertIn('일부',title)
        self.assertIn('Cover (1)',text)
        self.assertIn('누적 0',text)
        _, text = result_text(dict(status='NO_REMOVAL',accepted_removals=0,required_removals=2,
                                   chain=[],remaining=['0','1','2'],max_additional_support=None),{})
        self.assertNotIn('지지 최대 0',text)

if __name__=='__main__':
    unittest.main()
