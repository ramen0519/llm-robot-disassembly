"""Live display contracts without a simulator, display, or network."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch
from caseplanner.desktop_preview import describe, read_frame, read_window


class DesktopPreview(unittest.TestCase):
    def test_transient_or_reused_slot_is_not_shown(self):
        with patch('caseplanner.desktop_preview.optional_json', return_value={'seq':5,'stage':'path','views':{'top':'a','oblique':'b'}}):
            self.assertIsNone(read_frame(Path('.'),1,4))
            self.assertEqual(read_frame(Path('.'),5,4)['seq'],5)

    def test_ring_bounds_and_missing_index(self):
        for bad in (None, {}, {'version':1,'first':1,'latest':10,'slots':4}):
            with patch('caseplanner.desktop_preview.optional_json',return_value=bad):
                self.assertIsNone(read_window(Path('.')))
        good={'version':1,'first':7,'latest':10,'slots':4,'last_by_stage':{'path':5,'stability':9}}
        with patch('caseplanner.desktop_preview.optional_json',return_value=good):
            self.assertEqual(read_window(Path('.')).last_by_stage,{'stability':9})

    def test_colour_legend_distinguishes_observation_and_outcome(self):
        row=dict(stage='stability',target='1',status='not_passed',check=8,displacement_mm=2.5,reported=['3'])
        label=describe(row,{'1':'덮개','3':'핀'},'실시간')
        for word in ('덮개 제거 후','미통과','파랑 = 자유','2.50 mm','지목한 부품 핀'):
            self.assertIn(word,label)
        row.update(stage='path',action=[0,0,1],status='checking')
        label=describe(row,{},'기록 재생')
        self.assertIn('+Z',label)
        self.assertNotIn('지목',label)

    def test_new_frames_publish_while_previous_reader_is_open(self):
        from caseplanner.desktop_preview import FrameStore, HISTORY, frame_name
        with tempfile.TemporaryDirectory(dir=os.environ.get('PLANNER_TEST_TMPDIR')) as folder:
            store=FrameStore(Path(folder)/'live')
            row=dict(stage='path',views={'top':'a','oblique':'b'})
            store.publish(row)
            first=store.folder/frame_name('path',1)
            with first.open() as previous:
                for _ in range(HISTORY+1):
                    store.publish(dict(row,stage='stability'))
                latest=read_window(store.folder)
                self.assertEqual(latest.latest,HISTORY+2)
                self.assertEqual(latest.first,3)
                self.assertEqual(read_frame(store.folder,latest.latest,latest.slots)['stage'],'stability')
                self.assertIn('"seq":1',previous.read())
            store.finish(0)
            self.assertFalse(first.exists())

    @unittest.skipUnless(os.name=='nt','Windows form')
    def test_checkbox_is_limited_to_physics_runs(self):
        from caseplanner.desktop_job import DEMO, job_arguments
        frm=dict(source=DEMO,mode='gnn',minutes='1',attempts='2')
        self.assertIn('--live-view',job_arguments(frm))
        self.assertNotIn('--live-view',job_arguments(dict(frm,live_view=False)))
        self.assertNotIn('--live-view',job_arguments(dict(frm,mode='prepare')))
