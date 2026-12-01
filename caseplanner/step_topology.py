"""OCCT topology audit, kept independent of any product or presumed joint."""
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedMapOfShape


def indexed(shape, kind):
    result=TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape,kind,result)
    return [result.FindKey(i) for i in range(1,result.Extent()+1)]


def solid_records(shape):
    solids=indexed(shape,TopAbs_SOLID)
    rows=[]
    for i,item in enumerate(solids,1):
        box=Bnd_Box()
        BRepBndLib.AddOptimal_s(item,box,False,False)
        props=GProp_GProps()
        BRepGProp.VolumeProperties_s(item,props)
        rows.append(dict(id='solid/%d'%i,bounds_local_mm=list(box.Get()) if not box.IsVoid() else None,
                         center_of_mass_local_mm=list(props.CentreOfMass().Coord()),signed_volume_mm3=props.Mass()))
    return rows


def surface_domains(shape):
    solids=indexed(shape,TopAbs_SOLID)
    if not solids: return [shape]
    source=TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape,TopAbs_FACE,source)
    used=set()
    for solid in solids:
        face_ids={source.FindIndex(face) for face in indexed(solid,TopAbs_FACE)}
        if used.intersection(face_ids): return [shape]
        used.update(face_ids)
    return solids if used==set(range(1,source.Extent()+1)) else [shape]
