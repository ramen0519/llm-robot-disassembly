"""Read-only, sampled RedMax preview for a serial planner. Only detached poses reach the renderer."""
import base64
import io
from collections import deque
import threading
import time
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import numpy as np

from .desktop_preview import FrameStore, atomic_json

DIRECTIONS = {'oblique': (1, 1, 1), 'top': (0, 0, 1)}
TARGET = (224, 85, 56)
FREE = (65, 143, 215)
FIXED = (65, 141, 129)
CONTEXT = (162, 171, 177)


class PreviewWriter:
    def __init__(self, scene, folder):
        self.scene = scene
        self.files = FrameStore(folder)
        self.pending = deque()
        self.ready = threading.Condition()
        self.done = False
        self.dropped = 0
        self.thread = threading.Thread(target=self.run, name='RedMax-preview', daemon=True)
        self.thread.start()

    def submit(self, frame):
        # Preserve a brief residual check amid a burst of six path directions.
        with self.ready:
            if len(self.pending) >= 12:
                def retention(item):
                    return (int(item['stage']=='stability' and bool(item['free'])),
                            int(item['status']!='checking'), int(item['sample']==0))
                lowest = min(range(len(self.pending)), key=lambda i: retention(self.pending[i]))
                del self.pending[lowest]
                self.dropped += 1
            self.pending.append(frame)
            self.ready.notify()

    def close(self):
        with self.ready:
            self.done = True
            self.ready.notify()
        self.thread.join(timeout=8)

    def run(self):
        cameras, active = {}, None
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.pending or self.done)
                if not self.pending:
                    break
                frame = self.pending.popleft()
            try:
                initial, poses = frame.pop('initial'), frame.pop('poses')
                if active != frame['check']:
                    initial_world = self.scene.world(initial)
                    cameras = {}
                    for view, direction in DIRECTIONS.items():
                        basis, center, half = self.scene.camera(initial_world, direction)
                        cameras[view] = (basis, center, 1.4 * half)
                    active = frame['check']
                palette = {part: CONTEXT for part in poses}
                if frame['stage'] == 'path':
                    palette[frame['target']] = TARGET
                else:
                    palette.update({p: FREE for p in frame['free']})
                    palette.update({p: FIXED for p in frame['fixed']})
                pictures = {}
                world = self.scene.world(poses)
                for view, (basis, center, half) in cameras.items():
                    # Keep the starting center. Expand the frame only if real movement would be cropped.
                    for vertices in world.values():
                        projected = vertices @ basis[:, :2] - center[:2]
                        half = max(half, 1.05 * float(np.max(np.abs(projected))))
                    cameras[view] = (basis, center, half)
                    image = self.scene.render(poses, world=world, camera=cameras[view], colors=palette, size=384)
                    buf = io.BytesIO()
                    image.save(buf, format='PNG', compress_level=1)
                    pictures[view] = base64.b64encode(buf.getvalue()).decode('ascii')
                self.files.publish(dict(frame, views=pictures))
            except Exception as exc:
                # Media is optional. Preserve the planner's original outcome on display faults.
                try:
                    atomic_json(self.files.folder/'display_error.json', dict(error=type(exc).__name__, detail=str(exc)))
                except OSError:
                    pass
        try:
            self.files.finish(self.dropped)
        except OSError as exc:
            print('Live preview summary unavailable:', type(exc).__name__, flush=True)


class Capture:
    def __init__(self, writer):
        self.writer = writer
        self.active = None
        self.target = None
        self.count = 0

    def begin(self, planner, stage, action):
        self.count += 1
        if stage == 'path':
            self.target = str(planner.part_move)
        return dict(check=self.count, stage=stage, target=self.target, tick=0, initial=None,
                    fixed=list(planner.parts_fix) if stage == 'stability' else [],
                    free=list(planner.parts_move) if stage == 'stability' else [],
                    ids=(list(planner.parts_fix) + ([self.target] if stage == 'path' else list(planner.parts_move))),
                    action=None if action is None else [float(v) for v in action], last_at=0., checker=None)

    def sample(self, planner, status='checking', reported=()):
        ctx = self.active
        try:
            now = time.monotonic()
            n = ctx['tick']
            if status == 'checking' and n not in (0, 16) and now-ctx['last_at'] < .12:
                return
            if ctx['initial'] is None:
                initial = {p: np.asarray(planner.sim.get_body_E0j('part'+p)).copy() for p in ctx['ids']}
                ctx['initial'] = initial
                poses = initial
            else:
                moving = [ctx['target']] if ctx['stage']=='path' else ctx['free']
                poses = dict(ctx['initial'])
                for p in moving:
                    poses[p] = np.asarray(planner.sim.get_body_E0j('part'+p)).copy()
            distance = None
            checker = ctx['checker']
            if ctx['stage'] == 'path':
                p = ctx['target']
                distance = float(np.linalg.norm(poses[p][:3,3]-ctx['initial'][p][:3,3])) * 10
            elif checker is not None and ctx['free']:
                distance = max(float(checker.dist_his_map[p][-1]) for p in ctx['free']) * 10
            self.writer.submit(dict(check=ctx['check'], stage=ctx['stage'], status=status, target=ctx['target'],
                    action=ctx['action'], fixed=ctx['fixed'], free=ctx['free'], reported=list(reported),
                    captured_at=time.time(), sample=n, displacement_mm=distance, initial=ctx['initial'], poses=poses))
            ctx['last_at'] = now
        except Exception:
            # Pose access or visual transport cannot determine a physical pass/fail.
            return

    def attach(self, ph, stack):
        def check_wrapper(original, stage):
            @wraps(original)
            def checked(planner, *args, **kwargs):
                action = (args[0] if args else kwargs.get('action')) if stage=='path' else None
                prior = self.active
                self.active = self.begin(planner, stage, action)
                try:
                    result = original(planner, *args, **kwargs)
                    if self.active['initial'] is not None:
                        passed = bool(result[0] if isinstance(result, tuple) else result)
                        detail = result[1] if stage=='stability' and isinstance(result, tuple) else None
                        status = 'pass' if passed else ('timeout' if stage=='stability' and detail is None else 'not_passed')
                        self.sample(planner, status, () if detail is None else detail)
                    return result
                except Exception:
                    if self.active['initial'] is not None:
                        self.sample(planner, 'interrupted')
                    raise
                finally:
                    self.active = prior
            return checked

        path = ph.MultiPartPathPlanner
        checker = ph.StabilityChecker
        stable = ph.MultiPartStabilityPlanner
        get_state, setup, update = path.get_state, checker.update_sim, checker.update_status

        @wraps(get_state)
        def state(planner):
            result = get_state(planner)
            ctx = self.active
            if ctx is not None and ctx['stage']=='path':
                if ctx['tick'] % 8 == 0:
                    self.sample(planner)
                ctx['tick'] += 1
            return result

        @wraps(setup)
        def initial(instance, *args, **kwargs):
            result = setup(instance, *args, **kwargs)
            if self.active is not None and self.active['stage']=='stability':
                self.active['checker'] = instance
                self.sample(instance)
            return result

        @wraps(update)
        def moved(instance):
            result = update(instance)
            if self.active is not None and self.active['checker'] is instance:
                self.active['tick'] = instance.n_step
                if instance.n_step % 8 == 0:
                    self.sample(instance)
            return result

        for cls, method, hook in [(path,'check_success',check_wrapper(path.check_success,'path')),
                                  (stable,'check_success',check_wrapper(stable.check_success,'stability')),
                                  (path,'get_state',state), (checker,'update_sim',initial),
                                  (checker,'update_status',moved)]:
            stack.enter_context(patch.object(cls, method, hook))


@contextmanager
def live_checks(scene=None, folder=None):
    if scene is None:
        yield
        return
    from plan_sequence import physics_planner
    try:
        writer = PreviewWriter(scene, folder)
    except OSError as exc:
        print('Live preview unavailable:', type(exc).__name__, flush=True)
        yield
        return
    try:
        with ExitStack() as stack:
            Capture(writer).attach(physics_planner, stack)
            yield
    finally:
        writer.close()
