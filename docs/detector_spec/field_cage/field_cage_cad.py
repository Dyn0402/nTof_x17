#!/usr/bin/env python3
"""field_cage_cad.py [STEP] -- the field-cage ring pattern, read from the MX17 module CAD.

The mechanical CAD (Solid Edge, Timote Dannely-Lamborion, 5 June 2026, "MX17 2026 v1.3 05 06 2026.stp"; Stephan
resent the same file on 16 Dec 2026) holds four identical "drift field PCB" parts lining the 410 mm aperture of
the gas frame. The CAD draws the copper of each ring as a band 17 um proud of the inner face of the board. This
script places every board in the assembly frame, finds the bands on the gas side, and writes them as depths above
the bottom of the gas frame (= the mesh plane within 0.1 mm), together with the holes through the board.

Needs OCP (the CadQuery venv):  ~/.venvs/cq/bin/python -I docs/detector_spec/field_cage/field_cage_cad.py
Default STEP: $WORK_DATA/lnl_x17/cad/mx17_module/MX17 2026 v1.3 05 06 2026.stp (md5 18f1987e...; also on EOS).
Writes out/field_cage_cad.json next to this script.
"""
import json
import os
import sys
from pathlib import Path

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.Bnd import Bnd_Box
from OCP.GProp import GProp_GProps
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_DocumentTool

WD = os.environ.get('WORK_DATA', '/media/ucla/work')
STEP = sys.argv[1] if len(sys.argv) > 1 else f'{WD}/lnl_x17/cad/mx17_module/MX17 2026 v1.3 05 06 2026.stp'
OUT = Path(__file__).resolve().parent / 'out' / 'field_cage_cad.json'


def bbox(s):
    b = Bnd_Box(); BRepBndLib.Add_s(s, b); return b.Get()


def area(f):
    g = GProp_GProps(); BRepGProp.SurfaceProperties_s(f, g); return g.Mass()


def main():
    doc = TDocStd_Document(TCollection_ExtendedString('d'))
    r = STEPCAFControl_Reader(); r.SetNameMode(True)
    if r.ReadFile(STEP) != 1:
        sys.exit(f'cannot read {STEP}')
    r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name(L):
        nm = TDataStd_Name()
        return nm.Get().ToExtString() if L.FindAttribute(TDataStd_Name.GetID_s(), nm) else ''

    placed = {}

    def walk(L, loc):
        comps = TDF_LabelSequence(); st.GetComponents_s(L, comps)
        for i in range(1, comps.Length() + 1):
            C = comps.Value(i); R = TDF_Label(); st.GetReferredShape_s(C, R)
            l2 = loc.Multiplied(st.GetLocation_s(C))
            if st.IsAssembly_s(R):
                walk(R, l2)
            else:
                placed.setdefault(name(R), []).append(st.GetShape_s(R).Moved(l2))

    top = TDF_LabelSequence(); st.GetFreeShapes(top)
    walk(top.Value(1), TopLoc_Location())

    frame = bbox(placed['Alu gas flange'][0]); z_mesh = frame[2]          # bottom of the 30 mm gas frame
    cath = bbox(placed['Kapton drift'][0]); z_cath = cath[2]               # gas side of the cathode foil
    gas_centre = ((frame[0] + frame[3]) / 2, (frame[1] + frame[4]) / 2)

    boards = []
    for s in placed['drift field PCB']:
        x0, y0, z0, x1, y1, z1 = bbox(s)
        ax = 0 if (x1 - x0) < (y1 - y0) else 1                             # the thin axis = board normal
        faces = []
        e = TopExp_Explorer(s, TopAbs_FACE)
        while e.More():
            f = TopoDS.Face_s(e.Current()); a = BRepAdaptor_Surface(f)
            fb = bbox(f)
            if a.GetType().name == 'GeomAbs_Plane' and abs(fb[3 + ax] - fb[ax]) < 1e-3 and area(f) > 500:
                faces.append(dict(n=fb[ax], z0=fb[2], z1=fb[5], area=area(f)))
            elif a.GetType().name == 'GeomAbs_Cylinder':
                faces.append(dict(hole=True, d=round(fb[5] - fb[2], 2), zc=(fb[2] + fb[5]) / 2,
                                  t=(fb[1 - ax] + fb[4 - ax]) / 2))
            e.Next()
        planes = [f for f in faces if 'hole' not in f]
        # the gas side is the side nearer the chamber centre; its faces come in two levels (bare FR4, copper)
        c = gas_centre[ax]
        levels = sorted({round(f['n'], 3) for f in planes}, key=lambda n: abs(n - c))
        copper_level, bare_level = levels[0], levels[1]
        outer_level = levels[-1]
        bands = sorted(({'from_mm': round(f['z0'] - z_mesh, 3), 'to_mm': round(f['z1'] - z_mesh, 3),
                         'copper': round(f['n'], 3) == copper_level} for f in planes
                        if round(f['n'], 3) in (copper_level, bare_level)), key=lambda b: b['from_mm'])
        holes = sorted(({'diameter_mm': f['d'], 'depth_mm': round(f['zc'] - z_mesh, 2)} for f in faces if 'hole' in f),
                       key=lambda h: (h['depth_mm'], h['diameter_mm']))
        boards.append(dict(length_mm=round(max(x1 - x0, y1 - y0), 2), thickness_mm=round(min(x1 - x0, y1 - y0), 3),
                           height_mm=round(z1 - z0, 3), copper_um=round(1e3 * abs(copper_level - bare_level), 1),
                           board_um=round(1e3 * abs(outer_level - bare_level), 1),
                           bottom_mm=round(z0 - z_mesh, 3), top_mm=round(z1 - z_mesh, 3),
                           bands=bands, holes=holes))

    same = all(b['bands'] == boards[0]['bands'] for b in boards)
    res = dict(step=STEP, z_mesh_frame_bottom=z_mesh, readout_top=bbox(placed['PCB readout'][0])[5],
               cathode_depth_mm=round(z_cath - z_mesh, 3), n_boards=len(boards), boards_identical=same,
               board=boards[0], all_boards=boards)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    b = boards[0]
    print(f'{len(boards)} boards, identical: {same}; {b["length_mm"]} x {b["thickness_mm"]} x {b["height_mm"]} mm, '
          f'copper {b["copper_um"]} um; cathode at {res["cathode_depth_mm"]} mm')
    for band in b['bands']:
        print(f'  {band["from_mm"]:6.2f} - {band["to_mm"]:6.2f} mm  {"COPPER" if band["copper"] else "bare"}')
    for h in b['holes']:
        print(f'  hole d={h["diameter_mm"]} mm at depth {h["depth_mm"]} mm')
    print(f'-> {OUT}')


if __name__ == '__main__':
    main()
