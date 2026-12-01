"""Isolated Python 3.10 worker: XCAF occurrence tree, no heuristic solid splitting."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.runtime' / 'ocp'))
if __package__:
    from .step_cylinder import exact_cylinder
else:
    from step_cylinder import exact_cylinder
from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString, TCollection_AsciiString
from OCP.TColStd import TColStd_SequenceOfAsciiString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool as ST


def label_id(label):
    text = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, text)
    return text.ToCString()


def name(label):
    obj = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), obj):
        return obj.Get().ToExtString()
    return None


def mesh(shape,dest,linear=.05,angular=.15):
    from step_topology import surface_domains
    BRepMesh_IncrementalMesh(shape,linear,False,angular,False)
    offset,total=0,0
    ranges=[]
    with dest.open('x',encoding='ascii') as stream:
        for domain in surface_domains(shape):
            start=total
            faces=TopExp_Explorer(domain,TopAbs_FACE)
            while faces.More():
                face=TopoDS.Face_s(faces.Current())
                loc=TopLoc_Location()
                tri=BRep_Tool.Triangulation_s(face,loc)
                if tri is None: raise ValueError('unmeshed STEP face')
                for i in range(1,tri.NbNodes()+1):
                    p=tri.Node(i).Transformed(loc.Transformation())
                    stream.write('v %.15g %.15g %.15g\n'%(p.X(),p.Y(),p.Z()))
                for i in range(1,tri.NbTriangles()+1):
                    a,b,c=tri.Triangle(i).Get()
                    if face.Orientation()==TopAbs_REVERSED: b,c=c,b
                    stream.write('f %d %d %d\n'%(a+offset,b+offset,c+offset))
                total+=tri.NbTriangles()
                offset+=tri.NbNodes()
                faces.Next()
            ranges.append([start,total])
    if not total: raise ValueError('empty STEP definition')
    return ranges


def convert(source, out, max_parts=128, scope='whole'):
    from collections import Counter
    from step_topology import solid_records
    from OCP.TopAbs import TopAbs_SOLID
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_FACE
    doc = TDocStd_Document(TCollection_ExtendedString('BinXCAF'))
    reader = STEPCAFControl_Reader()
    if reader.ReadFile(str(source)) != IFSelect_RetDone:
        raise ValueError('STEP read failed')
    units_seq = [TColStd_SequenceOfAsciiString() for _ in range(3)]
    reader.Reader().FileUnits(*units_seq)
    units = [units_seq[0].Value(i).ToCString() for i in range(1, units_seq[0].Length()+1)]
    if not units:
        raise ValueError('STEP units unknown')
    reader.ChangeReader().SetSystemLengthUnit(1.0)
    if not reader.Transfer(doc):
        raise ValueError('STEP transfer failed')
    roots = TDF_LabelSequence()
    XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()).GetFreeShapes(roots)
    nodes, definitions, shapes = [], {}, {}

    def matrix(loc):
        tr = loc.Transformation()
        return [[tr.Value(i,j) for j in range(1,5)] for i in range(1,4)] + [[0,0,0,1]]

    def visit(occ, parent_loc, parent_path, ancestry):
        definition, where = occ, parent_loc
        if ST.IsReference_s(occ):
            definition = TDF_Label()
            if not ST.GetReferredShape_s(occ, definition):
                raise ValueError('broken STEP occurrence')
            where = parent_loc.Multiplied(ST.GetLocation_s(occ))
        key, entry = label_id(definition), label_id(occ)
        path = parent_path + '/' + entry
        if key in ancestry:
            raise ValueError('cyclic XCAF occurrence tree')
        children = TDF_LabelSequence()
        grouped = ST.GetComponents_s(definition, children) and children.Length() > 0
        row = dict(path=path, parent=parent_path or None, occurrence_label=entry,
                   occurrence_name=name(occ), definition_label=key, cad_name=name(definition))
        nodes.append(row)
        if grouped:
            row.update(kind='assembly', assembly_matrix_mm=matrix(where))
            row['surface_leaves'] = sum(visit(children.Value(i), where, path, ancestry | {key})
                                        for i in range(1, children.Length()+1))
            return row['surface_leaves']
        shape = ST.GetShape_s(definition)
        if key not in definitions:
            local = shape.Located(TopLoc_Location())
            topo = {}
            for kind, tag in ((TopAbs_SOLID, 'solids'), (TopAbs_FACE, 'faces')):
                indexed = TopTools_IndexedMapOfShape()
                TopExp.MapShapes_s(local,kind,indexed)
                topo[tag] = indexed.Extent()
            if topo['solids'] > 1:
                topo['solid_ids'] = solid_records(local)
            definitions[key] = topo
            shapes[key] = local
        topo = definitions[key]
        row.update({k:topo[k] for k in ('solids','faces')}, kind='part' if topo['faces'] else 'empty',
                   assembly_matrix_mm=matrix(where.Multiplied(shape.Location())))
        return int(bool(topo['faces']))

    for i in range(1,roots.Length()+1):
        visit(roots.Value(i),TopLoc_Location(),'',set())
    leaves = [n for n in nodes if n['kind']=='part']
    empty = [n for n in nodes if n['kind']=='empty']
    assemblies = [n for n in nodes if n['kind']=='assembly']
    counts = Counter(n['definition_label'] for n in assemblies)
    selection = None
    selected = leaves
    issue = None
    if scope == 'repeated-module':
        candidates = [n for n in assemblies if counts[n['definition_label']] >= 2
                      and 2 <= n['surface_leaves'] <= max_parts]
        if candidates:
            # Largest bounded repeated subassembly; stable source traversal breaks ties.
            selection = max(candidates, key=lambda n:n['surface_leaves'])
            selected = [n for n in leaves if n['path'].startswith(selection['path'] + '/')]
        else:
            selected = []
            issue = ('unsupported_structure','no bounded repeated CAD subassembly')
    if len(selected)>max_parts:
        issue = ('scale_budget','planning occurrence limit reached before triangulation')
    elif len(selected)<2 and not issue:
        issue = ('missing_boundaries','fewer than two explicit surface occurrences')
    with (out/'hierarchy.json').open('x') as h:
        json.dump(dict(nodes=nodes, definitions=definitions),h,ensure_ascii=False)
    summary=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), scope=scope,
                 step_declared_length_units=units, geometry_unit='mm', logical_occurrences=len(leaves),
                 definition_count=len(definitions), surface_definitions=len(set(n['definition_label'] for n in leaves)),
                 solid_instances=sum(n['solids'] for n in leaves), empty_occurrences=len(empty),
                 assembly_occurrences=len(assemblies), selected_occurrences=len(selected), max_planning_parts=max_parts,
                 selected_root=selection['path'] if selection else None,
                 identical_assembly_occurrences=counts[selection['definition_label']] if selection else None,
                 selected_solid_instances=sum(n['solids'] for n in selected),
                 compound_occurrences=[dict(path=n['path'],solids=n['solids']) for n in selected if n['solids']>1],
                 hierarchy='source/hierarchy.json', grouping='One CAD surface occurrence per rigid planning body. Internal solid boundaries have no independent motion evidence.',
                 non_surface_occurrences=empty, diagnostic=dict(category=issue[0],detail=issue[1]) if issue else None)
    with (out/'census.json').open('x') as h:
        json.dump(summary,h,ensure_ascii=False,indent=2)
    if issue:
        # A visual inventory has its own bound. It never creates candidate parts or physical evidence.
        relevant=selected if selection is not None else leaves
        keys=sorted({n['definition_label'] for n in relevant})
        if relevant and len(keys)<=64 and len(relevant)<=2048 and sum(definitions[k]['faces'] for k in keys)<=30000:
            overview=out/'cad_overview'
            overview.mkdir()
            index={}
            for i,k in enumerate(keys):
                filename='display_%03d.obj'%i
                ranges=mesh(shapes[k],overview/filename,linear=.6,angular=.45)
                index[k]=dict(mesh=filename,triangles=ranges[-1][-1])
            with (overview/'recipe.json').open('x') as h:
                json.dump(dict(definitions=index,occurrences=[dict(path=n['path'],definition=n['definition_label'],pose=n['assembly_matrix_mm']) for n in relevant]),h)
        return
    records, meshes = [], {}
    for n in selected:
        key = n['definition_label']
        if key not in meshes:
            geom = 'shape_%03d' % len(meshes)
            ranges=mesh(shapes[key], out/(geom+'.obj'))
            try:
                primitive = exact_cylinder(shapes[key])
            except RuntimeError:
                primitive = None
            meshes[key] = geom, primitive, ranges
        geom, primitive, ranges = meshes[key]
        records.append(dict(n, part_id=str(len(records)), geometry_id=geom, mesh=geom+'.obj',
                            verified_primitive=primitive, triangle_domains=ranges, occurrence_path=n['path'], mesh_coordinate_frame='part_local'))
    with (out/'occurrences.json').open('x') as h:
        json.dump(dict(unit='mm',step_declared_length_units=units,backend='OCCT XCAF',
                       linear_deflection_mm=.05,angular_deflection_rad=.15,
                       non_surface_occurrences=empty,parts=records),h,ensure_ascii=False)


if __name__=='__main__':
    convert(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 128,
            sys.argv[4] if len(sys.argv)>4 else 'whole')
