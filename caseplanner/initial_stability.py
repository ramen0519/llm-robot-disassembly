"""Test the intact assembly in its input pose with the same native verifier as DFS."""
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from . import ASAP_COMMIT
from .gravity import gravity_vector, measured_gravity, stability_gravity
from .io import location, read, sha, write

DEFAULT_TIMEOUT = 105.0


def _measure(prepared, asap, scratch, base, profile):
    git = ['git', '--no-optional-locks', '-C', str(asap)]
    if subprocess.check_output(git + ['rev-parse','HEAD'], text=True).strip() != ASAP_COMMIT:
        raise ValueError('unreviewed ASAP revision')
    subprocess.run(git + ['diff','--quiet','HEAD','--','plan_sequence/physics_planner.py',
                          'plan_sequence/sim_string.py'], check=True)
    sys.path.insert(0, str(asap))
    from plan_sequence import physics_planner as physics

    mapping = read(prepared / 'part_mapping.json')
    geometry = read(prepared / 'geometry.json')
    native = prepared / 'native'
    config = location(native / 'config.json')
    ids = sorted(mapping)
    if (len(ids) < 2 or set(read(config)) != set(ids)
            or {p['part_id'] for p in geometry['parts']} != set(ids)
            or any(not pid.isascii() or not pid.isdigit() for pid in ids)
            or (base is not None and base not in ids)):
        raise ValueError('inconsistent native assembly or fixed base')
    shutil.copyfile(config, scratch / 'config.json')
    for pid in ids:
        name = pid + '.obj'
        dest = scratch / name
        shutil.copyfile(location(native / name), dest)
        if sha(dest) != mapping[pid]['native_mesh_sha256']:
            raise ValueError('prepared mesh changed: ' + pid)

    fixed = [] if base is None else [base]
    free = [pid for pid in ids if pid != base]
    observed = []

    class ObservedChecker(physics.StabilityChecker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            observed.append(self)

    with stability_gravity(profile), patch.object(physics, 'StabilityChecker', ObservedChecker):
        planner = physics.MultiPartStabilityPlanner(str(asap / 'assets'), str(scratch),
                        fixed, free, pose=None, save_sdf=False, allow_gap=False)
        gravity = measured_gravity(planner.sim, profile)
        dt = float(planner.sim.options.h)
        write(scratch / 'loaded.json', dict(asap_commit=ASAP_COMMIT, native_config_sha256=sha(scratch/'config.json'),
              redmax_sha256=sha(physics.redmax.__file__), gravity_measured_cm_s2=gravity, step_seconds=dt,
              max_steps=int(physics.MAX_STEP), contact_tolerance_cm=float(physics.CONTACT_EPS),
              max_displacement_cm=float(physics.POS_FAR_THRESHOLD)))
        ok, flagged = planner.check_success(max_step=physics.MAX_STEP)
    steps = observed[0].n_step
    if ok:
        if flagged is not None or steps != physics.MAX_STEP:
            raise RuntimeError('unexpected native success evidence')
        status, reason = 'PASS', 'completed_native_window'
    elif flagged and set(flagged).issubset(free):
        status = 'REJECTED'
        reason = 'initial_part_disconnected' if steps == 0 else 'displacement_or_contact_lost'
    else:
        status, reason = 'UNKNOWN', 'inconclusive_native_result'
    return dict(status=status, reason=reason, flagged_part_ids=list(flagged or []),
                measured_steps=steps, simulated_seconds=round(steps * dt, 9))


def assess(prepared, output, asap, base, profile, timeout=DEFAULT_TIMEOUT):
    """Run one isolated scene; bound imports, SDF construction and integration together."""
    timeout = float(timeout)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('initial stability timeout must be finite and positive')
    prepared, output, asap = map(location, (prepared, output, asap))
    geometry = read(prepared / 'geometry.json')
    record = dict(schema='redmax_initial_stability/v1', engine='RedMax', pose='input',
                  source_hash=geometry['source_hash'], part_count=len(geometry['parts']),
                  fixed_base=base, additional_supports=[], removed_parts=[], allow_gap=False,
                  gravity_profile=profile, gravity_requested_cm_s2=list(gravity_vector(profile)),
                  timeout_seconds=timeout, flagged_part_ids=[], measured_steps=None, simulated_seconds=None)
    started = time.monotonic()
    write(output / 'initial_stability_started.json', dict(status='RUNNING', **record))
    try:
        with tempfile.TemporaryDirectory(prefix='intact_redmax_', dir='/dev/shm') as tmp:
            scratch = Path(tmp)
            cmd = [sys.executable, '-B', '-m', 'caseplanner.initial_stability', str(prepared),
                   str(asap), str(scratch), base or '', profile]
            env = dict(os.environ)
            env.pop('OPENAI_API_KEY', None)
            try:
                with (scratch / 'worker.log').open('wb') as log:
                    proc = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parents[1]),
                                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                timeout=timeout)
                if proc.returncode != 0:
                    with (scratch / 'worker.log').open('rb') as log:
                        log.seek(max(0, log.seek(0, 2) - 1700))
                        detail = log.read().decode('utf-8', 'replace')
                    record.update(status='ERROR', reason='native_worker_error', detail=detail.strip())
                else:
                    record.update(read(scratch / 'measured.json'))
            except subprocess.TimeoutExpired:
                record.update(status='UNKNOWN', reason='wall_time_limit')
            # The native process can be killed in the middle of writing; only complete files count.
            if (scratch / 'loaded.json').exists():
                try:
                    record.update(read(scratch / 'loaded.json'))
                except ValueError:
                    if record['status'] == 'PASS':
                        raise
    except (OSError, ValueError, KeyError) as exc:
        record.update(status='ERROR', reason='preflight_error', detail=str(exc))
    record.update(elapsed_seconds=round(time.monotonic()-started, 4))
    write(output / 'initial_stability.json', record)
    return record


def preflight_stop(output, record):
    error = record['status'] == 'ERROR'
    write(output / 'result.json', dict(status='ERROR' if error else 'NOT_RUN', stage='initial_stability',
          physics_backend='redmax', outcome='initial_verifier_error' if error else 'initial_stability_unknown',
          detail=record.get('detail', record['reason']), initial_stability=record, api_calls=0,
          accepted_removals=0, new_cases=[], guidance_count=0))
    return 2 if error else 3


if __name__ == '__main__':
    prepared_dir, asap_root, tmp_dir = map(location, sys.argv[1:4])
    value = _measure(prepared_dir, asap_root, tmp_dir, sys.argv[4] or None, sys.argv[5])
    write(tmp_dir / 'measured.json', value)
