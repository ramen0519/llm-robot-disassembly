"""Initial CAD features for retrieval; runtime motion and later removals are not query features."""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .io import read

METHOD = 'initial-cad-part-relations/v1'
RANKING = 'role-matched-top3/v1'
STAGES = {'path': ('path_search_failed', 'timeout'),
          'stability': ('stability_failed', 'initial_disconnected', 'timeout')}


def measured_frame(vertices, faces):
    """Uniform triangle-area moments, unaffected by tessellation density or rigid rotations."""
    tri = np.asarray(vertices, dtype=float)[faces]
    if not len(tri) or not np.isfinite(tri).all():
        raise ValueError('invalid surface vertices')
    edge = tri[:, 1:] - tri[:, :1]
    areas = np.linalg.norm(np.cross(edge[:, 0], edge[:, 1]), axis=1)
    if not math.isfinite(float(areas.sum())) or areas.sum() <= 0:
        raise ValueError('part has no measurable surface')
    weights = areas / areas.sum()
    center = weights @ tri.mean(axis=1)
    tri = tri - center
    # E[xxT] on a triangle = (sum vi viT + (sum vi)(sum vi)T) / 12.
    sums = tri.sum(axis=1)
    cov = (np.einsum('n,nij,nik->jk', weights, tri, tri, optimize=True)
           + (sums * weights[:, None]).T @ sums) / 12.
    values, axes = np.linalg.eigh(cov)
    spread = np.sqrt(np.maximum(0., values[::-1]))
    radius = float(np.linalg.norm(tri, axis=2).max())
    if not radius or spread[0] <= 0:
        raise ValueError('part has zero extent')
    shape = dict(radius_mm=radius, spread_ratio=(spread / spread[0]).tolist())
    # Signs are arbitrary. Near-symmetric axes have no reproducible direction.
    directions = [axes[:, 2] if spread[1] < .90 * spread[0] else None,
                  axes[:, 0] if spread[2] < .90 * spread[1] else None]
    return center, directions, shape


class Geometry:
    def __init__(self, scene, distances):
        self.scene = scene
        self.parts = {p['part_id']: p for p in scene.geom['parts']}
        self.distances = {frozenset(r['parts']): r for r in distances}
        self.frames = {}

    @classmethod
    def from_input(cls, scene, folder):
        return cls(scene, read(folder / 'surface_distances.json'))

    def frame(self, part):
        if part not in self.frames:
            verts, faces = self.scene.meshes[part]
            pose = self.scene.assembled[part]
            world_mm = (verts @ pose[:3, :3].T + pose[:3, 3]) * 10.
            self.frames[part] = measured_frame(world_mm, faces)
        return self.frames[part]

    def part(self, part):
        center, _, shape = self.frame(part)
        return dict(part_id=part, bbox_xyz_mm=self.parts[part]['bbox_size_mm'],
                    surface_center_xyz_mm=center.tolist(), **shape)

    def pair(self, target, other):
        a, axes_a, shape_a = self.frame(target)
        b, axes_b, shape_b = self.frame(other)
        delta = b - a
        distance = float(np.linalg.norm(delta))
        scale = shape_a['radius_mm'] + shape_b['radius_mm']
        row = self.distances.get(frozenset((target, other)), {})
        gap = row.get('min_mesh_surface_distance_mm')
        if gap is None or not math.isfinite(gap) or gap < 0:
            raise ValueError('missing measured CAD surface gap')
        align = [min(1., abs(float(delta @ axis)) / distance)
                 if axis is not None and distance > 1e-8 * scale else None
                 for axis in axes_a + axes_b]
        return dict(part=self.part(other), center_offset_xyz_mm=delta.tolist(),
                    center_distance_mm=distance, surface_gap_mm=gap,
                    center_distance_scaled=distance/scale, surface_gap_scaled=gap/scale,
                    radius_ratio=shape_b['radius_mm']/shape_a['radius_mm'],
                    axis_alignment=align)

    def failure(self, obs, present):
        stage, outcome = obs['stage'], obs['outcome']
        if outcome not in STAGES.get(stage, ()):
            return None
        target = obs['target_part']
        if stage == 'stability':
            ids = (obs.get('evidence') or {}).get('returned_part_ids') or []
            role = 'reported_by_stability_check'
        else:
            # Legacy path snapshots stored only endpoint neighbours in "related".
            ids = obs.get('endpoint_neighbour_ids', obs.get('related')) or []
            role = 'near_at_path_endpoint'
        if not ids or target not in present or not set(ids).issubset(set(present) - {target}):
            return None
        return dict(stage=stage, outcome=outcome, role=role, target=self.part(target),
                    neighbours=[self.pair(target, p) for p in sorted(set(ids))])


def rel_delta(a, b):
    return abs(a-b) / max(a, b, 1e-7)


def shape_difference(a, b):
    # Shape proportions carry more weight than absolute size for cross-product transfer.
    shape = sum(rel_delta(x, y) for x, y in zip(a['spread_ratio'][1:], b['spread_ratio'][1:])) / 2.
    return .8 * shape + .2 * rel_delta(a['radius_mm'], b['radius_mm'])


def placement_difference(a, b):
    gaps = [abs(a[k]-b[k])/(1.+max(a[k],b[k])) for k in ('center_distance_scaled','surface_gap_scaled')]
    gaps.append(rel_delta(a['radius_ratio'], b['radius_ratio']))
    angles = [abs(x-y) for x,y in zip(a['axis_alignment'], b['axis_alignment'])
              if x is not None and y is not None]
    if angles:
        gaps.append(sum(angles)/len(angles))
    return sum(gaps)/len(gaps)


def compare(query, candidate):
    """One-to-one matching of observed roles. No source IDs, image or recovery actions enter the score."""
    if not query or not candidate or any(query[k] != candidate[k] for k in ('stage','outcome','role')):
        return None
    left, right = query['neighbours'], candidate['neighbours']
    if not left or not right:
        return None
    shape = np.array([[shape_difference(x['part'], y['part']) for y in right] for x in left])
    layout = np.array([[placement_difference(x, y) for y in right] for x in left])
    rows, cols = linear_sum_assignment(shape + layout)
    n = max(len(left), len(right))
    unmatched = n - len(rows)
    components = dict(target_shape=1.-shape_difference(query['target'],candidate['target']),
                      neighbour_shape=1.-(float(shape[rows,cols].sum())+unmatched)/n,
                      initial_layout=1.-(float(layout[rows,cols].sum())+unmatched)/n)
    return sum(components.values())/len(components), components


def compact_query(query):
    def summary(p):
        return dict(part_id=p['part_id'], spread_ratio=[round(v,2) for v in p['spread_ratio']],
                    surface_radius_mm=round(p['radius_mm'],2))
    ordered = sorted(query['neighbours'], key=lambda p: (p['surface_gap_mm'], p['center_distance_mm'], p['part']['part_id']))
    return dict(role=query['role'], target=summary(query['target']), total=len(ordered),
                nearest_in_initial_cad=[dict(summary(p['part']), center_distance_mm=round(p['center_distance_mm'],2),
                                            surface_gap_mm=round(p['surface_gap_mm'],3),
                                            center_distance_scaled=round(p['center_distance_scaled'],2),
                                            radius_ratio=round(p['radius_ratio'],2),
                                            axis_alignment=[None if x is None else round(x,2) for x in p['axis_alignment']])
                                        for p in ordered[:3]])
