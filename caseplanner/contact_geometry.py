"""As-built CAD shape annotations in millimetres."""
from .io import write


def write_profile(out, parts, mappings, step_primitives, source_hash):
    rows = {}
    for pid, part in parts.items():
        geom = step_primitives.get(pid)
        mesh = mappings[pid]
        rows[pid] = dict(native_mesh=mesh['native_mesh'], native_sha256=mesh['native_mesh_sha256'],
                         pose=part['assembly_pose'], geometry_id=part['geometry_id'],
                         closed_mesh=part['volume_status']=='closed_oriented_mesh',
                         shape=geom or {'type':'source_mesh'})
    profile = dict(schema='initial_contact_geometry/v1', source_hash=source_hash, units='mm',
                   exact_cylinders=sum(r['shape']['type']=='cylinder' for r in rows.values()), parts=rows)
    write(out/'contact_geometry.json', profile)
    return profile
