"""Generate the three simple CAD solids used by the desktop example. Units are mm."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / '.runtime/ocp'))
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool

out = root/'examples/desktop_demo/three_parts.step'
if out.exists():
    raise FileExistsError(out)
doc = TDocStd_Document(TCollection_ExtendedString('BinXCAF'))
table = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
solids = [('Base plate', BRepPrimAPI_MakeBox(gp_Pnt(-10,-7.5,0),20,15,2).Shape()),
          ('Square block', BRepPrimAPI_MakeBox(gp_Pnt(-7,-2,2),4,4,4).Shape()),
          ('Round pin', BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5,0,2),gp_Dir(0,0,1)),2,4).Shape())]
for name, shape in solids:
    label = table.AddShape(shape, False)
    TDataStd_Name.Set_s(label, TCollection_ExtendedString(name))
writer = STEPCAFControl_Writer()
writer.SetNameMode(True)
assert writer.Transfer(doc)
assert writer.Write(str(out)) == IFSelect_RetDone
