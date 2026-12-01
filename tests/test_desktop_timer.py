"""Exercise the Windows timer through the same Tk buttons as the desktop launcher."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(os.name == 'nt', 'Windows desktop UI')
class DesktopTimerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools_dir = str(Path(__file__).resolve().parents[1] / 'tools')
        sys.path.insert(0, tools_dir)
        try:
            import disassembly_desktop
        finally:
            sys.path.remove(tools_dir)
        cls.ui = disassembly_desktop

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('PLANNER_TEST_TMPDIR'))
        self.addCleanup(temp.cleanup)
        self.jobs = Path(temp.name)
        self.job = self.jobs / '01'
        (self.job / 'run' / 'input').mkdir(parents=True)
        self.root = self.ui.tk.Tk()
        self.root.withdraw()
        self.app = self.ui.PlannerWindow(self.root)
        self.app.set_source(self.ui.DEMO)
        self.app.live_enabled.set(False)
        self.proc = Mock()
        self.proc.poll.return_value = None

    def tearDown(self):
        self.root.update_idletasks()
        self.app.busy = False
        self.app.close()

    def until(self, check):
        deadline = time.monotonic() + 8
        while not check() and time.monotonic() < deadline:
            self.root.update()
            time.sleep(0.01)
        self.assertTrue(check(), (self.app.output_title.get(), self.app.elapsed.get()))

    def put(self, name, value):
        (self.job / name).write_text(json.dumps(value), encoding='utf-8')

    def test_click_ticks_during_launch_and_silent_physics_and_stops(self):
        release = Event()

        def slow_start(form, started_at):
            if not release.wait(8):
                raise RuntimeError('test launcher timed out')
            return self.job, self.proc

        with patch.object(self.ui, 'start_job', side_effect=slow_start) as start:
            try:
                self.app.go.invoke()
                self.assertEqual(self.app.elapsed.get(), '경과 0초')
                self.assertEqual(self.app.output_title.get(), '시작 준비 중')
                self.assertEqual(str(self.app.go.cget('text')), '분해 진행 중…')
                self.assertTrue(self.app.go.instate(['disabled']))
                self.app.launch('gnn')
                self.until(lambda: self.app.elapsed.get() == '경과 1초')
                self.assertEqual(self.app.output_title.get(), '시작 준비 중')
            finally:
                release.set()
            self.until(lambda: self.app.output_title.get() == 'CAD 읽는 중')
            shutil.copyfile(self.ui.DEMO.parent / 'oblique.png', self.job / 'run/input/oblique.png')
            self.until(lambda: self.app.elapsed.get() == '경과 2초')
            self.assertEqual(self.app.output_title.get(), '초기 안정성 검사 준비 중')
            self.put('run/input/initial_stability_started.json', {'status':'RUNNING'})
            self.until(lambda: self.app.output_title.get() == 'RedMax 초기 안정성 검사 중')
            self.put('run/input/initial_stability.json', {'status':'PASS','fixed_base':'0','simulated_seconds':1})
            self.until(lambda: self.app.output_title.get() == '순서 탐색 및 물리검사 중')
            self.assertIn('관측 1초', self.app.text.get('1.0','end'))
            self.assertGreaterEqual(time.monotonic() - self.app.started_at, 3)
            start.assert_called_once()
            self.put('run/result.json', dict(status='COMPLETE', accepted_removals=2,
                     required_removals=2, chain=[{'part': '2'}, {'part': '1'}], remaining=['0']))
            self.put('exit.json', {'code': 0, 'elapsed_seconds': 3})
            self.until(lambda: not self.app.busy)
            self.assertEqual(self.app.output_title.get(), '전체 분해 완료')
            self.assertEqual(self.app.elapsed.get(), '총 3초')
            self.assertIsNone(self.app.timer)
            self.assertTrue(self.app.go.instate(['!disabled']))

            start.side_effect = OSError('실행기 준비 실패')
            self.app.preview.invoke()
            self.assertEqual(self.app.elapsed.get(), '경과 0초')
            self.until(lambda: not self.app.busy)
            self.assertEqual(self.app.output_title.get(), '시작 실패')
            self.assertIn('실행기 준비 실패', self.app.text.get('1.0', 'end'))
            self.assertIsNone(self.app.timer)

    def test_expired_worker_without_an_exit_record_freezes_clock(self):
        self.proc.poll.return_value = self.proc.returncode = 2
        with patch.object(self.ui, 'start_job', return_value=(self.job, self.proc)):
            self.app.go.invoke()
            self.until(lambda: not self.app.busy)
        self.assertEqual(self.app.output_title.get(), '실행 중단')
        self.assertTrue(self.app.elapsed.get().startswith('총 '))
        self.assertIsNone(self.app.timer)

    def test_recent_jobs_display_saved_duration_or_leave_it_blank(self):
        self.put('request.json', {'mode': 'gnn', 'source': str(self.ui.DEMO)})
        self.put('exit.json', {'code': 2})
        with patch.object(self.ui, 'JOBS', self.jobs):
            self.app.recent.invoke()
            self.assertEqual(self.app.elapsed.get(), '')
            self.put('exit.json', {'code': 2, 'elapsed_seconds': 62})
            self.app.recent.invoke()
            self.assertEqual(self.app.elapsed.get(), '총 1분 02초')
        self.assertFalse(self.app.busy)
        self.assertIsNone(self.app.timer)
        self.app.set_source(self.ui.DEMO)
        self.assertEqual(self.app.elapsed.get(), '')

    def test_declined_paid_start_does_not_start_clock_or_worker(self):
        self.app.method.set('astra')
        with patch.object(self.ui.messagebox, 'askyesno', return_value=False), \
                patch.object(self.ui, 'start_job') as start:
            self.app.go.invoke()
        self.assertFalse(self.app.busy)
        self.assertIsNone(self.app.timer)
        self.assertEqual(self.app.elapsed.get(), '')
        start.assert_not_called()

    def test_exit_record_published_as_the_worker_exits_is_used(self):
        def finish():
            self.put('exit.json', {'code': 3, 'elapsed_seconds': 16})
            return 3

        self.proc.poll.side_effect = finish
        with patch.object(self.ui, 'start_job', return_value=(self.job, self.proc)):
            self.app.go.invoke()
            self.until(lambda: not self.app.busy)
        self.assertEqual(self.app.elapsed.get(), '총 16초')

    def test_confirmed_paid_start_uses_same_timer(self):
        self.app.method.set('astra')

        def approve(*args, **kwargs):
            self.assertFalse(self.app.busy)
            self.assertEqual(self.app.elapsed.get(), '')
            return True

        self.put('exit.json', {'code': 2, 'elapsed_seconds': 1})
        with patch.object(self.ui.messagebox, 'askyesno', side_effect=approve), \
                patch.object(self.ui, 'start_job', return_value=(self.job, self.proc)) as start:
            self.app.go.invoke()
            self.assertEqual(self.app.elapsed.get(), '경과 0초')
            self.until(lambda: not self.app.busy)
        self.assertTrue(start.call_args.args[0]['paid_consent'])
        self.assertEqual(self.app.elapsed.get(), '총 1초')

    def test_elapsed_display_boundaries(self):
        for seconds, text in [(0, '0초'), (59.9, '59초'), (60, '1분 00초'), (3601, '1시간 00분 01초')]:
            with self.subTest(seconds=seconds):
                self.assertEqual(self.ui.duration_text(seconds), text)


if __name__ == '__main__':
    unittest.main()
