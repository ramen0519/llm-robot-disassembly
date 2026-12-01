"""Conservative recognition from the local STEP solid, before tessellation."""
import math

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.TopAbs import TopAbs_COMPOUND, TopAbs_COMPSOLID, TopAbs_FACE, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Iterator


def exact_cylinder(shape):
    # A compound with a second shape (even an unattached face) is not a cylinder.
    while shape.ShapeType() in (TopAbs_COMPOUND, TopAbs_COMPSOLID):
        children = TopoDS_Iterator(shape)
        if not children.More():
            return None
        shape = children.Value()
        children.Next()
        if children.More():
            return None
    if shape.ShapeType() != TopAbs_SOLID:
        return None
    walls, caps = [], []
    faces = TopExp_Explorer(shape, TopAbs_FACE)
    while faces.More():
        surface = BRepAdaptor_Surface(TopoDS.Face_s(faces.Current()), True)
        kind = surface.GetType()
        if kind == GeomAbs_Cylinder:
            walls.append(surface.Cylinder())
        elif kind == GeomAbs_Plane:
            caps.append(surface.Plane())
        else:
            return None
        faces.Next()
    if not walls or len(caps) < 2:
        return None
    wall = walls[0]
    radius = wall.Radius()
    origin = wall.Location().Coord()
    axis = wall.Axis().Direction().Coord()
    if axis[max(range(3), key=lambda i: abs(axis[i]))] < 0:
        axis = tuple(-x for x in axis)
    def projection(point):
        return sum((x-y)*d for x, y, d in zip(point, origin, axis))
    def parallel(direction):
        along = sum(p*q for p,q in zip(direction,axis))
        return math.hypot(*(u-v*along for u,v in zip(direction,axis))) <= 1e-8
    eps = max(1e-7, radius*1e-8)
    for other in walls:
        p = other.Location().Coord()
        along = projection(p)
        if (abs(other.Radius()-radius) > eps or not parallel(other.Axis().Direction().Coord())
                or math.dist(p, tuple(x+along*d for x,d in zip(origin,axis))) > eps):
            return None
    if not all(parallel(p.Axis().Direction().Coord()) for p in caps):
        return None
    heights = [projection(p.Location().Coord()) for p in caps]
    lo, hi = min(heights), max(heights)
    if hi-lo <= eps or any(min(abs(z-lo),abs(z-hi)) > eps for z in heights):
        return None
    if not BRepCheck_Analyzer(shape).IsValid():
        return None
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    if not math.isclose(props.Mass(), math.pi*radius**2*(hi-lo), rel_tol=1e-7):
        return None
    return dict(type='cylinder', radius_mm=radius, endpoints_local_mm=[
        [x+z*d for x,d in zip(origin,axis)] for z in (lo,hi)])
