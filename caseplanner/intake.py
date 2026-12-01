"""Boundary-aware input records. No product-specific names, selection or reference orders."""
import math
from pathlib import Path
from .io import digest, read, sha, write, location


class IntakeError(ValueError):
    def __init__(self, category, detail):
        self.category = category
        super().__init__(detail)


def source_identity(files, scope, parent_sha256, selected_root, part_ids):
    if scope == 'whole':
        return digest(files)
    if scope != 'repeated-module' or not selected_root or parent_sha256 not in files.values() or not part_ids:
        raise ValueError('invalid derived CAD identity')
    return digest(dict(parent=parent_sha256, scope=scope, occurrence_root=selected_root, mapping=sorted(part_ids)))


def provenance(source, output):
    record = dict(file=source.name, origin='local_input', url=None, revision=None, license=None)
    if source.is_file():
        record['sha256'] = sha(source)
        side = location(source.with_name(source.name+'.provenance.json'))
        if side.is_file():
            metadata = read(side)
            if metadata.get('download_sha256') != record['sha256']:
                raise IntakeError('conversion_error', 'source provenance hash mismatch')
            # No catalog notes, captions, orders or external sidecar prompts enter model data.
            record.update(origin='hash_matched_sidecar', url=metadata.get('pinned_source_file_url'),
                          revision=metadata.get('checked_commit'), license=metadata.get('license_as_observed'),
                          dataset_id=metadata.get('dataset_id'), original_path=metadata.get('relative_source_path'))
    write(output/'source_provenance.json',record)
    return record


def obj_parts(source, out, unit, max_parts):
    """OBJ uses file-wide vertex indices. Extract explicit object sections without moving their vertices."""
    vertices, groups, current = [], [], None
    for line_no, line in enumerate(source.open(encoding='utf-8-sig',errors='strict'),1):
        words = line.partition('#')[0].split()
        if not words:
            continue
        tag = words[0]
        try:
            if tag == 'v':
                coords = tuple(map(float,words[1:4]))
                if len(coords)!=3 or not all(map(math.isfinite,coords)):
                    raise ValueError('invalid vertex')
                vertices.append(coords)
            elif tag == 'o':
                current = ((' '.join(words[1:]) or 'unnamed'), [])
                groups.append(current)
            elif tag == 'f':
                if current is None:
                    current = ('unnamed', [])
                    groups.append(current)
                refs = []
                for corner in words[1:]:
                    idx = int(corner.split('/')[0])
                    pos = idx-1 if idx>0 else len(vertices)+idx
                    if idx==0 or pos<0 or pos>=len(vertices):
                        raise ValueError('invalid vertex index')
                    refs.append(pos)
                if len(refs)<3:
                    raise ValueError('face has less than 3 vertices')
                current[1].append(refs)
            elif tag in ('curv','surf'):
                raise IntakeError('unsupported_structure','OBJ freeform surface needs tessellation')
        except (ValueError, IndexError) as exc:
            if isinstance(exc,IntakeError): raise
            raise IntakeError('conversion_error','OBJ line %s: %s'%(line_no,exc)) from exc
    used_groups=[(i,n,fs) for i,(n,fs) in enumerate(groups) if fs]
    issue = ('missing_boundaries','single OBJ has fewer than two populated object sections') if len(used_groups)<2 else None
    if len(used_groups)>max_parts: issue=('scale_budget','OBJ object count exceeds planning limit')
    write(out/'census.json',dict(scope='whole',logical_occurrences=len(used_groups),selected_occurrences=len(used_groups),
        solid_instances=None,empty_occurrences=sum(not f for _,f in groups),objects=[n for n,_ in groups],
        grouping='explicit OBJ object sections',max_planning_parts=max_parts,diagnostic=dict(category=issue[0],detail=issue[1]) if issue else None))
    if issue: raise IntakeError(*issue)
    rows=[]
    for i,name,faces in used_groups:
        used=sorted({ref for face in faces for ref in face})
        remap={v:n for n,v in enumerate(used,1)}
        filename='object_%04d.obj'%i
        # Isolate extracted working meshes from the copied original, including identical names.
        filename='split_'+filename if filename == source.name else filename
        with (out/filename).open('x', encoding='ascii') as stream:
            for idx in used: stream.write('v %.17g %.17g %.17g\n'%vertices[idx])
            for face in faces: stream.write('f '+' '.join(str(remap[k]) for k in face)+'\n')
        rows.append(dict(part_id=str(i),cad_name=name,mesh=filename,mesh_coordinate_frame='assembly',
                         occurrence_path='object/%d'%i,assembly_matrix_mm=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]))
    return dict(unit=unit or 'mm',parts=rows)


def stage_result(run, category, detail, stage, status='NOT_RUN'):
    # An input stop has no observed physical rejection or fabricated assembly sequence.
    summary=dict(status=status,stage=stage,outcome=category,detail=detail,
                 physics_status='NOT_RUN' if stage in ('input','verifier_preflight') else 'see_run_logs')
    if stage in ('input','verifier_preflight'):
        summary.update(api_calls=0,accepted_removals=0,new_cases=[],guidance_count=0)
    write(run/'diagnostic.json',summary)
    if not (run/'result.json').exists(): write(run/'result.json',summary)

def overview(raw,out):
    """Render the complete located CAD for input diagnosis, with a separate display budget."""
    import numpy as np
    import trimesh
    from .images import Scene, CAMERA
    from .geometry import vertices_after
    recipe=raw/'cad_overview/recipe.json'
    if not recipe.is_file():
        write(out/'views.json',dict(status='not_rendered',reason='CAD overview preparation limit'))
        return
    try:
        data=read(recipe)
        ntri=sum(data['definitions'][n['definition']]['triangles'] for n in data['occurrences'])
        if ntri>3500000:
            write(out/'views.json',dict(status='not_rendered',triangles=ntri,reason='CAD overview display limit'))
            return
        meshes={}
        for k,v in data['definitions'].items():
            t=trimesh.load_mesh(str(recipe.parent/v['mesh']),process=False,skip_materials=True,maintain_order=True)
            meshes[k]=(np.asarray(t.vertices),np.asarray(t.faces))
        scene=Scene.__new__(Scene)
        scene.meshes={}
        world={}
        for row in data['occurrences']:
            p=row['path']
            vertices,faces=meshes[row['definition']]
            scene.meshes[p]=vertices,faces
            world[p]=vertices_after(vertices,np.array(row['pose']))
        for name,angle in [('top',(0,0,1)),('oblique',(1,1,1))]:
            scene.render({},out/(name+'.png'),world=world,direction=angle)
        write(out/'views.json',dict(status='rendered',purpose='input diagnosis',camera=CAMERA,
            scope='all available located surface occurrences',occurrences=len(world),triangles=ntri,
            display_deflection_mm=.6,display_deflection_rad=.45,frame='CAD assembly mm',top=[0,0,1],oblique=[1,1,1]))
    except (ValueError, OSError, RuntimeError) as exc:
        write(out/'views.json',dict(status='render_error',detail=str(exc)))
