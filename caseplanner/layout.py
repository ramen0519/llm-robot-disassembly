"""Describe the supplied assembly layout using only measured mesh distances and its stated tolerance."""
import math


def layout_summary(geom,pairs):
    by_id={p['part_id']:p for p in geom['parts']}
    adjacency={p:set() for p in by_id}
    distances={}
    for row in pairs:
        a,b=row['parts']
        if row['within_tolerance'] is True:
            adjacency[a].add(b)
            adjacency[b].add(a)
        distances[frozenset((a,b))]=row['min_mesh_surface_distance_mm']
    todo=set(by_id)
    components=[]
    while todo:
        seen=set()
        stack=[min(todo)]
        while stack:
            part=stack.pop()
            if part in seen: continue
            seen.add(part)
            stack.extend(adjacency[part]-seen)
        todo-=seen
        components.append(sorted(seen))
    components.sort(key=lambda c:(-len(c),c))
    largest=set(components[0])
    clearance={}
    for p in sorted(set(by_id)-largest):
        values=[distances[frozenset((p,q))] for q in largest]
        finite=[v for v in values if v is not None and math.isfinite(v)]
        clearance[p]=min(finite) if len(finite)==len(values) else None
    extents=[]
    for axis in range(3):
        lo=min(p['bbox_center_mm'][axis]-p['bbox_size_mm'][axis]/2 for p in by_id.values())
        hi=max(p['bbox_center_mm'][axis]+p['bbox_size_mm'][axis]/2 for p in by_id.values())
        extents.append(hi-lo)
    return dict(method='FCL surface proximity at the input pose',tolerance_mm=geom['tolerance_mm'],
                assembly_extents_mm=extents,components=components,isolated_parts=sorted(p for p,edges in adjacency.items() if not edges),
                clearance_to_largest_component_mm=clearance,
                geometric_intersections=sum(row['intersecting_triangles'] for row in pairs),
                note='Distances describe geometry only. CAD attachment, support and intended placement require independent evidence.')
