"""Gravity for residual stability in the project's centimetre-based, serial ASAP worker."""
from contextlib import contextmanager
from functools import wraps
from math import isclose, isfinite
from unittest.mock import patch
from xml.etree import ElementTree


# World Z is up. The CAD adapter converts every input to cm before simulation.
DEFAULT_STABILITY_GRAVITY = 'asap'
ASAP_GRAVITY_CM_S2 = -9.8
EARTH_GRAVITY_CM_S2 = -980.665
EARTH_VECTOR_CM_S2 = (0.0, 0.0, EARTH_GRAVITY_CM_S2)


class GravityError(ValueError):
    """The loaded stability gravity does not match the requested profile."""


def gravity_vector(profile):
    if profile == 'asap':
        return (0.0, 0.0, ASAP_GRAVITY_CM_S2)
    if profile == 'earth':
        return EARTH_VECTOR_CM_S2
    raise GravityError('Unknown stability gravity profile: ' + str(profile))


def require_earth_profile(profile):
    if profile != 'earth':
        raise GravityError('Research disassembly requires Earth gravity (-980.665 cm/s^2).')


def measured_gravity(sim, profile):
    expected = gravity_vector(profile)
    values = tuple(float(value) for value in sim.options.gravity)
    if len(values) != 3 or not all(isclose(x, y, rel_tol=0, abs_tol=1e-8)
                                   for x, y in zip(values, expected)):
        raise GravityError('RedMax loaded gravity %r cm/s^2; expected %r' % (values, expected))
    return list(values)


def measured_earth_gravity(sim):
    return measured_gravity(sim, 'earth')


@contextmanager
def stability_gravity(profile=DEFAULT_STABILITY_GRAVITY):
    """Keep the stock stability XML for ASAP; override downward acceleration only for Earth."""
    gravity_vector(profile)

    from plan_sequence import physics_planner
    build = physics_planner.get_stability_sim_string

    @wraps(build)
    def build_scene(assembly_dir, parts_fix, parts_move, gravity=True, *args, **kwargs):
        xml = build(assembly_dir, parts_fix, parts_move, gravity, *args, **kwargs)
        if not gravity:
            return xml
        root = ElementTree.fromstring(xml)
        option = root.find('option')
        if option is None or option.get('unit', 'cm-g') != 'cm-g':
            raise GravityError('Expected a cm-g RedMax stability scene')
        if profile == 'asap':
            return xml
        option.set('gravity', '0 0 ' + str(EARTH_GRAVITY_CM_S2))
        return ElementTree.tostring(root, encoding='unicode')

    with patch.object(physics_planner, 'get_stability_sim_string', build_scene):
        yield


@contextmanager
def research_physics(asset_folder, run, profile=DEFAULT_STABILITY_GRAVITY):
    """Verify engine gravity before ranking and before each loaded stability check."""
    import redmax_py
    from plan_sequence import physics_planner as physics
    from .io import append, write

    with stability_gravity(profile):
        # No geometry or SDF is needed to test the official builder and the installed engine.
        xml = physics.get_stability_sim_string('', [], [], mat_dict={})
        probe = redmax_py.Simulation(xml, str(asset_folder))
        proof = dict(unit='cm/s^2', profile=profile, expected=list(gravity_vector(profile)),
                     measured=[float(x) for x in probe.options.gravity],
                     source='RedMax options for a gravity-enabled stability scene')
        try:
            measured_gravity(probe, profile)
        except GravityError:
            proof['measured'] = [x if isfinite(x) else None for x in proof['measured']]
            write(run/'gravity_preflight.json', dict(proof, status='FAIL'))
            raise
        write(run/'gravity_preflight.json', dict(proof, status='PASS'))
        del probe

        init = physics.MultiPartStabilityPlanner.__init__

        @wraps(init)
        def verified_init(planner, *args, **kwargs):
            init(planner, *args, **kwargs)
            row = dict(measured=[float(x) for x in planner.sim.options.gravity], unit='cm/s^2', profile=profile,
                       fixed=list(planner.parts_fix), free=list(planner.parts_move))
            try:
                measured_gravity(planner.sim, profile)
            except GravityError as exc:
                row['measured'] = [x if isfinite(x) else None for x in row['measured']]
                append(run/'stability_gravity.jsonl', dict(row, status='FAIL'))
                if not (run/'gravity_error.json').exists():
                    write(run/'gravity_error.json', dict(row, error=str(exc)))
                raise
            append(run/'stability_gravity.jsonl', dict(row, status='PASS'))

        with patch.object(physics.MultiPartStabilityPlanner, '__init__', verified_init):
            yield
        # The upstream DFS catches exceptions and may return a partial tree.
        if (run/'gravity_error.json').exists():
            raise GravityError('RedMax stability gravity mismatch; see gravity_error.json')


def earth_research_physics(asset_folder, run):
    """Explicit Earth profile for previously recorded experiments."""
    return research_physics(asset_folder, run, 'earth')
