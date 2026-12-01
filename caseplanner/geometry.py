"""Produce local meshes, assembled geometry and native RedMax centimetre input."""
import itertools
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import trimesh
import fcl
from scipy.spatial.transform import Rotation
from .io import location, read, sha, write
from .contact_geometry import write_profile

SCALE = {'mm':1., 'cm':10., 'm':1000., 'inch':25.4}


def rigid(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4,4) or not np.isfinite(matrix).all() or
        not np.allclose(matrix[3], [0,0,0,1]) or
        not np.allclose(matrix[:3,:3].T @ matrix[:3,:3],np.eye(3),atol=1e-7) or
        not np.isclose(np.linalg.det(matrix[:3,:3]),1.)):
        raise ValueError('expected rigid local-to-assembly transform')
    return matrix


def vertices_after(vertices, matrix):
    return np.asarray(vertices) @ matrix[:3,:3].T + matrix[:3,3]


def native_manifest(folder, unit, already_assembled):
    if unit not in SCALE:
        raise ValueError('OBJ needs declared length unit')
    config = read(folder/'config.json') if (folder/'config.json').exists() else None
    if config and already_assembled:
        raise ValueError('ambiguous already-applied final pose')
    if not config and not already_assembled:
        raise ValueError('OBJ needs explicit assembled frame or occurrence manifest')
    rows = []
    for p in sorted(p for p in folder.iterdir() if p.suffix.lower()=='.obj' and location(p).is_file()):
        mat = np.eye(4)
        if config:
            values = config[p.stem]['final_state']
            if len(values) not in (3,6):
                raise ValueError('invalid ASAP final_state')
            mat[:3,3] = np.array(values[:3])*SCALE[unit]
            if len(values)==6:
                mat[:3,:3] = Rotation.from_euler('xyz',values[3:]).as_matrix()
        rows.append(dict(part_id=p.stem, mesh=p.name, cad_name=None, assembly_matrix_mm=mat.tolist(),
            mesh_coordinate_frame='assembly' if already_assembled else 'part_local'))
    return dict(unit=unit,parts=rows)


def objwrite(path, vertices, faces):
    with path.open('x') as stream:
        np.savetxt(stream,vertices,fmt='v %.15g %.15g %.15g')
        np.savetxt(stream,faces+1,fmt='f %d %d %d')


def native_surface(vertices, faces, allow_poles=False):
    """Join split indices on the same part, preserving every triangle and its orientation."""
    def mesh(points, triangles):
        return trimesh.Trimesh(vertices=points, faces=triangles, process=False)

    closed = bool(mesh(vertices, faces).is_watertight)
    audit = dict(watertight=closed, indexing='original', vertices_in=len(vertices),
                 vertices_out=len(vertices), max_vertex_change_mm=0.0)
    if closed:
        return vertices, faces, audit
    # STEP triangulations can repeat edge vertices once per B-rep face. Round-off at a
    # periodic seam may differ by a few ULPs. Never bridge a CAD modelling gap or fill a hole.
    quantum = 64 * np.finfo(np.float64).eps * max(1., float(np.max(np.abs(vertices))))
    keys = [('identical_coordinates', vertices)]
    if quantum < 5e-8:
        keys.append(('numeric_seam', np.rint((vertices - vertices.min(axis=0)) / quantum)))
    for method, positions in keys:
        _, first, inverse = np.unique(positions, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        if len(first) == len(vertices):
            continue
        points, triangles = vertices[first], inverse[faces]
        collapsed=np.any(triangles==np.roll(triangles,1,axis=1),axis=1)
        if np.any(collapsed):
            if not allow_poles: continue
            triangles=triangles[~collapsed]  # zero extent after numerically identical pole coordinates are joined.
        change = float(np.max(np.linalg.norm(vertices - points[inverse], axis=1)))
        if change > min(1e-7, 2*quantum):
            continue
        candidate = mesh(points, triangles)
        if candidate.is_watertight and candidate.is_winding_consistent:
            audit.update(watertight=True, indexing=method, vertices_out=len(points), max_vertex_change_mm=change,collapsed_surface_triangles=int(collapsed.sum()))
            return points, triangles, audit
    return vertices, faces, audit


def native_domains(vertices, faces, domains):
    if not domains: return native_surface(vertices,faces)
    if domains[0][0]!=0 or domains[-1][1]!=len(faces) or any(a[1]!=b[0] for a,b in zip(domains,domains[1:])):
        raise ValueError('STEP triangle ownership differs from imported mesh')
    vv,ff,audits=[],[],[]
    offset=0
    for start,end in domains:
        use,local=np.unique(faces[start:end],return_inverse=True)
        points,triangles,audit=native_surface(vertices[use],local.reshape(-1,3),allow_poles=True)
        vv.append(points)
        ff.append(triangles+offset)
        offset+=len(points)
        audits.append(audit)
    return np.concatenate(vv),np.concatenate(ff),dict(watertight=all(a['watertight'] for a in audits),
        indexing='STEP topology domains',domains=len(domains),vertices_in=len(vertices),vertices_out=offset,
        max_vertex_change_mm=max(a['max_vertex_change_mm'] for a in audits),
        collapsed_surface_triangles=sum(a.get('collapsed_surface_triangles',0) for a in audits),
        domain_audit=audits)


def collision_mesh(world, faces):
    model=fcl.BVHModel()
    model.beginModel(len(world),len(faces))
    model.addSubModel(world,faces)
    model.endModel()
    return fcl.CollisionObject(model)


def prepare(source, out, assembly, unit=None, already_assembled=False, tolerance=.1,
            step_python='/usr/bin/python3', max_parts=128, scope='whole'):
    source=location(source)
    if not math.isfinite(tolerance) or tolerance<0:
        raise ValueError('invalid proximity tolerance')
    out.mkdir(parents=True,exist_ok=False)
    raw=out/'source'
    raw.mkdir()
    sim=out/'native'
    sim.mkdir()
    original={}
    is_step = source.suffix.lower() in ('.stp','.step')
    from .intake import IntakeError, provenance, obj_parts, source_identity
    info=provenance(source,out)
    assumption=None
    if scope!='whole' and not is_step:
        raise IntakeError('unsupported_structure','module extraction needs STEP hierarchy')
    if is_step:
        original[source.name]=sha(source)
        shutil.copyfile(source,raw/source.name)
        proc=subprocess.run([step_python,'-B',str(Path(__file__).with_name('step_xcaf.py')),str(raw/source.name),str(raw),
                             str(max_parts),scope],capture_output=True,text=True)
        if proc.returncode:
            detail=proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else 'STEP worker failed'
            raise IntakeError('missing_units' if 'units unknown' in detail else 'conversion_error',detail)
        census=read(raw/'census.json')
        if census['diagnostic']:
            issue=census['diagnostic']
            from .intake import overview
            overview(raw,out)
            raise IntakeError(issue['category'],issue['detail'])
        manifest=read(raw/'occurrences.json')
        folder=raw
    elif source.is_dir():
        folder=source
        has_config=(folder/'config.json').is_file()
        manifest=native_manifest(folder,unit or 'mm',already_assembled or not has_config)
        if not unit: assumption='unitless OBJ interpreted as mm'
        if has_config:
            original['config.json']=sha(folder/'config.json')
            shutil.copyfile(folder/'config.json',raw/'config.json')
    elif source.suffix.lower()=='.obj':
        original[source.name]=sha(source)
        shutil.copyfile(source,raw/source.name)
        folder=raw
        manifest=obj_parts(source,raw,unit,max_parts)
        if not unit: assumption='unitless OBJ interpreted as mm'
    elif source.suffix.lower()=='.json':
        folder=source.parent
        manifest=read(source)
        original[source.name]=sha(source)
        shutil.copyfile(source,raw/source.name)
    else:
        raise IntakeError('unsupported_format','expected assembled STEP/STP, multi-object OBJ or OBJ folder')
    if not (raw/'census.json').exists():
        count=len(manifest['parts'])
        write(raw/'census.json',dict(scope=scope,logical_occurrences=count,selected_occurrences=count,solid_instances=None,
              max_planning_parts=max_parts,grouping='part files or declared occurrences',diagnostic=None))
    if len(manifest['parts'])>max_parts: raise IntakeError('scale_budget','input exceeds planning occurrence limit')
    if len(manifest['parts'])<2: raise IntakeError('missing_boundaries','at least two identified parts required')
    unit=manifest['unit']
    if unit not in SCALE:
        raise ValueError('unknown original units')
    parts, mappings, objects,config = {},{},{},{}
    step_primitives = {}
    source_ids=[row['part_id'] for row in manifest['parts']]
    if (not all(isinstance(p,str) and p and not any(ord(c)<32 for c in p) for p in source_ids)
        or len(set(source_ids))!=len(source_ids)): raise ValueError('invalid or repeated source part id')
    # Upstream ASAP indexes its palette with int(id). Give named OBJ occurrences stable native IDs.
    used={p for p in source_ids if re.fullmatch(r'[0-9]+',p)}
    available=(str(n) for n in itertools.count() if str(n) not in used)
    aliases={p:(p if p in used else next(available)) for p in sorted(source_ids)}
    for row in manifest['parts']:
        original_id=row['part_id']
        pid=aliases[original_id]
        if is_step and row.get('verified_primitive'):
            step_primitives[pid] = row['verified_primitive']
        filename=row['mesh']
        if Path(filename).name!=filename or not filename.lower().endswith('.obj'):
            raise ValueError('mesh must be a sibling OBJ')
        meshpath=location(folder/filename)
        rawhash=sha(meshpath)
        if folder != raw:
            original[filename]=rawhash
            if not (raw/filename).exists():
                shutil.copyfile(meshpath,raw/filename)
        matrix=rigid(row['assembly_matrix_mm'])
        frame=row['mesh_coordinate_frame']
        if frame not in ('assembly','part_local'):
            raise ValueError('unknown mesh frame')
        mesh=trimesh.load_mesh(str(meshpath),process=False,maintain_order=True,skip_materials=True)
        if not isinstance(mesh,trimesh.Trimesh) or not len(mesh.faces):
            raise ValueError('invalid part mesh')
        mm=np.asarray(mesh.vertices,dtype=float)*SCALE[unit]
        if not np.isfinite(mm).all():
            raise ValueError('nonfinite mesh')
        local=vertices_after(mm,np.linalg.inv(matrix)) if frame=='assembly' else mm
        world=vertices_after(local,matrix)
        clean=trimesh.Trimesh(vertices=local,faces=mesh.faces,process=True)
        vol=float(clean.volume)
        good=clean.is_watertight and clean.is_winding_consistent and math.isfinite(vol) and vol>0
        low,high=world.min(axis=0),world.max(axis=0)
        rotation=Rotation.from_matrix(matrix[:3,:3])
        config[pid]={'final_state':(matrix[:3,3]/10).tolist()+rotation.as_euler('xyz').tolist()}
        native_vertices, native_faces, surface = native_domains(local, np.asarray(mesh.faces), row.get('triangle_domains'))
        if surface['watertight'] and not good:
            closed_mesh=trimesh.Trimesh(native_vertices,native_faces,process=False)
            vol=float(closed_mesh.volume)
            good=closed_mesh.is_winding_consistent and math.isfinite(vol) and vol>0
        # Byte-for-byte native reuse is possible when its existing triangle indices already work.
        if SCALE[unit]==10 and frame=='part_local' and surface['indexing']=='original':
            shutil.copyfile(meshpath,sim/(pid+'.obj'))
        else:
            objwrite(sim/(pid+'.obj'),native_vertices/10,native_faces)
        objects[pid]=collision_mesh(world,np.asarray(mesh.faces,dtype=np.int32))
        parts[pid]=dict(part_id=pid,source_part_id=original_id,geometry_id=row.get('geometry_id') or 'mesh-'+rawhash[:20],
            cad_name=row.get('cad_name'),bbox_size_mm=(high-low).tolist(),bbox_center_mm=((high+low)/2).tolist(),
            volume_mm3=vol if good else None,volume_status='closed_oriented_mesh' if good else 'unverified_mesh_volume',
            assembly_pose=dict(translation_mm=matrix[:3,3].tolist(),rotation_xyzw=rotation.as_quat().tolist()))
        mappings[pid]=dict(part_id=pid,source_part_id=original_id,geometry_id=parts[pid]['geometry_id'],source_mesh='source/'+filename,
            source_sha256=rawhash,mesh_coordinate_frame=frame,assembly_pose_applied_to_source_mesh=frame=='assembly',
            assembly_matrix_mm=matrix.tolist(),native_mesh='native/'+pid+'.obj',native_mesh_sha256=sha(sim/(pid+'.obj')),
            native_mesh_frame='part_local',native_surface=surface,occurrence_path=row.get('occurrence_path',original_id),
            source_solid_count=row.get('solids'),occurrence_label=row.get('occurrence_label'),definition_label=row.get('definition_label'))
    if len(parts)<2:
        raise ValueError('at least two distinct occurrences required')
    if source.is_dir() and not has_config and not already_assembled:
        centers=np.asarray([row['bbox_center_mm'] for row in parts.values()])
        if np.max(np.ptp(centers,axis=0)) < 1e-7:
            raise IntakeError('missing_placement','all separate OBJ centers coincide; common assembly placement is ambiguous')
    write(sim/'config.json',config)
    pairs=[]
    for a,b in itertools.combinations(sorted(parts),2):
        hit=fcl.collide(objects[a],objects[b],fcl.CollisionRequest(),fcl.CollisionResult())
        distance=0. if hit else float(fcl.distance(objects[a],objects[b],fcl.DistanceRequest(),fcl.DistanceResult()))
        valid=math.isfinite(distance) and distance>=0
        pairs.append(dict(parts=[a,b],min_mesh_surface_distance_mm=distance if valid else None,
                          within_tolerance=bool(distance<=tolerance) if valid else None,
                          method='FCL triangle BVH intersection/distance',intersecting_triangles=bool(hit)))
    selected_root = census['selected_root'] if is_step else None
    source_hash = source_identity(original, scope, info.get('sha256'), selected_root, mappings)
    output=dict(assembly_id=assembly,source_hash=source_hash,source_files=original,source_unit=unit,
        step_declared_units=manifest.get('step_declared_length_units'),coordinate_system=dict(reference_frame='assembly',
        length_unit='mm',rotation='xyzw',assembly_mm_to_native_cm=np.diag([.1,.1,.1,1]).tolist()),
        cad_intake=dict(scope=scope,source=info,parent_sha256=info.get('sha256'),
        selected_root=selected_root,planning_units=len(parts),unit_assumption=assumption,
        census='source/census.json',placement='embedded assembly coordinates' if not is_step and not (source.is_dir() and has_config) and source.suffix.lower()!='.json' else 'source occurrence transforms',
        rigid_units='one body per identified occurrence',non_rigid_or_joint_semantics='unverified'),
        tolerance_mm=tolerance,parts=list(parts.values()),nearby_relations=[p for p in pairs if p['within_tolerance']])
    write(out/'geometry.json',output)
    write(out/'part_mapping.json',mappings)
    write(out/'surface_distances.json',pairs)
    write_profile(out, parts, mappings, step_primitives, output['source_hash'])
    return output
