#!/usr/bin/env python3
"""Our own set-up (MX17 modules, scintillators, frame, capsule) as parts for the EAR2 room model -> parts/setup.json.

    ../../.venv/bin/python parts/build_setup.py          (needs numpy, shapely)

Every number carries its source here. Sources and conflicts are explained in research/SETUP.md.
Arm coordinates: W outward from the beam axis, U tangential, V = +y. (u, v, w) is right-handed.
Sources (short names used in the parts):
  SIM   MX17_Full_Geant origin/main f391c10, include/SimConfig.hh + GEOMETRY_COORDINATE_CONVENTION.md
  NB1   notebook page "Liquid centering", 17 July, PXL_20260717_164624282.jpg
  NB2   notebook page "Distance from SiPMs back to plastics", 17 July, PXL_20260717_164630425.jpg
  WB    whiteboard 30 June, PXL_20260630_100936126.MP.jpg
  CADM  module CAD "MX17 2026 v1.3 05 06 2026.stp" (via lnl_x17/planning/out/mx17_mesh.json)
  CADA  apparatus CAD of Oct 2025, box table lnl_x17/mechanics/ntof_mechanics.json (aligned columns)
  LED   docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md
  BA    bundle adjustment of 0701_094514086, 0701_094517324, 0707_073318604, 0702_WA0003; scale = chamber CAD
  P17   single-photo pose of 0717_090359234 (arm A); scale = liquid slab 450.6 x 451.2 mm, 3 px rms
"""
import json, math
from pathlib import Path
import numpy as np
from shapely.geometry import box as sbox
from shapely.ops import unary_union

H = Path(__file__).resolve().parent
MECH = Path.home() / "PycharmProjects/lnl_x17/mechanics/ntof_mechanics.json"
P = []
Y = np.array([0, 1., 0])
AX = dict(A=((0, 0, 1), (1, 0, 0)), B=((-1, 0, 0), (0, 0, 1)), C=((0, 0, -1), (-1, 0, 0)), D=((1, 0, 0), (0, 0, -1)))
# --- measured per arm (mm) -------------------------------------------------------------------------------------------
FACE = dict(A=204.5, B=204.0, C=204.5, D=204.0)      # WB: opposite window faces 40.9 (A-C) and 40.8 cm (B-D), halved
PIN = dict(A=16.35, B=15.75, C=17.3, D=15.5)         # WB: corner steps 3.27, 3.15, 3.46, 3.1 cm, halved (SIM); along -u
WALL_F, WALL_D = 110., 35.                           # SIM: window -> wall container; NB2 b = 3.5 cm (A, C, D; B blank)
GAP_PL = dict(A=63., B=61., C=61., D=65.)            # NB2 c: wall back -> plastics
GAP_LS = dict(A=123., B=127., C=127., D=123.)        # NB2 f: wall back -> "front edge of carbon"
LS_U = dict(A=6.3, B=-13.4, C=-17.4, D=8.3)          # NB1 a: 60 cm reference left edge -> slab, 8.1 6.1 5.7 8.3 cm
LS_V = dict(A=.6, B=.3, C=-.7, D=-.4)                # NB1 d + 6.8 cm + 62 cm enclosure (chain in SIM)
D0, D1 = "2026-06-30", "2026-07-09"                  # chambers in place (WB, 1 July photos); walls and plastics complete
DLS = "2026-07-14"


def euler(R):                                        # intrinsic XYZ, R = Rx Ry Rz (three.js Euler 'XYZ')
    b = math.asin(max(-1, min(1, R[0, 2])))
    if abs(R[0, 2]) < .999999:
        a, c = math.atan2(-R[1, 2], R[2, 2]), math.atan2(-R[0, 1], R[0, 0])
    else:
        a, c = math.atan2(R[2, 1], R[1, 1]), 0.
    return [round(math.degrees(q), 4) + 0. for q in (a, b, c)]


def add(id, name, group, shape, pos, material, conf, source, size_err, pos_err, note=None, R=None, dates=(None, None), **k):
    d = dict(id=id, name=name, group=group, shape=shape, pos=[round(float(q), 2) + 0. for q in pos], material=material)
    if R is not None and not np.allclose(R, np.eye(3)): d["rot"] = euler(R)
    d["density"] = k.pop("density", None)
    d.update({a: ([round(float(q), 3) for q in b] if a == "size" else b) for a, b in k.items()})
    if dates[0]: d["date_from"] = dates[0]
    if dates[1]: d["date_to"] = dates[1]
    d.update(confidence=conf, size_err_mm=size_err, pos_err_mm=pos_err, source=source)
    if note: d["note"] = note
    P.append(d)


class Arm:
    def __init__(s, a):
        s.a = a; s.w, s.u = (np.array(q, float) for q in AX[a])

    def at(s, W, U, V): return s.w * W + s.u * U + Y * V

    def box(s, id, name, group, w, u, v, *r, **k):
        """w, u, v = (lo, hi) in arm coordinates; the box stays aligned with the room axes"""
        c = s.at(sum(w) / 2, sum(u) / 2, sum(v) / 2)
        size = abs(s.w) * (w[1] - w[0]) + abs(s.u) * (u[1] - u[0]) + Y * (v[1] - v[0])
        add(f"{id}_{s.a}", f"{name}, arm {s.a}", group, "box", c, *r, size=size, **k)

    def cyl(s, id, name, group, c, axis, h, *r, shape="cyl", **k):
        """c = centre (W,U,V), axis 'u' 'v' or 'w'"""
        y = dict(u=s.u, v=Y, w=s.w)[axis]
        x = s.w if axis != "w" else s.u
        R = np.column_stack([x, y, np.cross(x, y)])
        add(f"{id}_{s.a}", f"{name}, arm {s.a}", group, shape, s.at(*c), *r, h=h, R=None if axis == "v" else R, **k)

    def plate(s, id, name, group, w0, t, poly, *r, **k):
        """polygon [(U,V)...] extruded from W = w0 over t"""
        R = np.column_stack([s.u, s.w, np.cross(s.u, s.w)])      # local x = u, local y = w, local z = u x w = -v
        add(f"{id}_{s.a}", f"{name}, arm {s.a}", group, "prism", s.at(w0, 0, 0), *r, R=R, h=t,
            poly=[[round(a, 2), round(-b, 2)] for a, b in poly], **k)


def ring(arm, id, name, group, w, out, inn, *r, **k):
    """rectangular frame of four boxes; out, inn = (u0,u1,v0,v1)"""
    o, i = out, inn
    for n, u, v in (("um", (o[0], i[0]), (o[2], o[3])), ("up", (i[1], o[1]), (o[2], o[3])),
                    ("vm", (i[0], i[1]), (o[2], i[2])), ("vp", (i[0], i[1]), (i[3], o[3]))):
        arm.box(f"{id}_{n}", name, group, w, u, v, *r, **k)


mech = json.loads(MECH.read_text())["parts"]
SIDE = dict(A="+Z", B="-X", C="-Z", D="+X")
kgm = 0.9                       # Bosch Rexroth 3842990720, 30x30 slot 8: 0.9 kg/m, 3.1 cm2 (dealer pages, see SETUP.md)

for a in "ABCD":
    m = Arm(a); F, s = FACE[a], PIN[a]
    dm = dict(dates=(D0, None))
    # ---------------------------------------------------------------- MX17 module: depths dr behind the window face
    W = lambda lo, hi: (F + lo, F + hi)
    U = lambda lo, hi: (lo - s, hi - s)
    src = "CADM + LED; placed with WB (window face, pinwheel)"
    r = ("drawing", src, .5, 2)
    det = "detector"
    m.box("mx17_window", "MX17 window, 60 um Mylar", det, W(0, .06), U(-220, 220), (-220, 220), "mylar", *r, **dm)
    ring(m, "mx17_flange", "MX17 window flange, Al 5 mm", det, W(.1, 5.1), (-220 - s, 220 - s, -220, 220),
         (-200.1 - s, 200.1 - s, -200.1, 200.1), "Al", *r, **dm)
    ring(m, "mx17_gasframe", "MX17 gas frame, Al 30 mm", det, W(5.1, 35.1), (-220 - s, 220 - s, -220, 220),
         (-205 - s, 205 - s, -205, 205), "Al", *r, note="Drift gap 30.0 mm in the CAD. The n_TOF tracks give 27.7 (A), "
         "29.1 (C), 26.7 mm (D), so the cathode foil is not where the CAD has it.", **dm)
    ring(m, "mx17_cage", "MX17 field-cage boards, FR4 1.6 mm", det, W(5.2, 35.0), (-205 - s, 205 - s, -205, 205),
         (-203.4 - s, 203.4 - s, -203.4, 203.4), "FR4", *r, **dm)
    m.box("mx17_cathode", "MX17 cathode, 50 um Kapton + 9 um Cu", det, W(5.1, 5.159), U(-203, 203), (-203, 203), "mylar",
          *r, density=round((50 * 1.42 + 9 * 8.96) / 59, 3), note="Kapton with copper, shown as Mylar; density is the "
          "average of the two layers.", **dm)
    m.box("mx17_gas", "MX17 gas", det, W(5.2, 35.0), U(-203.4, 203.4), (-203.4, 203.4), "gas_Ar", *r,
          note="Ar/iC4H10 90/10 in production; other gases before 7 July.", **dm)
    m.box("mx17_board", "MX17 readout board, 0.53 mm", det, W(35.1, 35.63), U(-250, 220), (-250, 220), "FR4", *r,
          note="Real board 0.53 mm (LED); the CAD draws 1.70 mm, and the 1.2 mm behind it stays empty here. The Rohacell "
          "is glued to the board, so the parts behind sit at the CAD depth, at most 1.2 mm off.", **dm)
    m.box("mx17_foam", "MX17 Rohacell, 5 mm", det, W(36.7, 41.7), U(-250, 220), (-250, 220), "plastic", *r,
          density=.052, mass_kg=.0573, note="Rohacell 51 (G4 material); mass from the CAD volume, 1102 cm3.", **dm)
    ring(m, "mx17_support", "MX17 support plate, Al 8 mm", det, W(41.7, 49.7), (-250 - s, 220 - s, -250, 220),
         (-201 - s, 201 - s, -201, 201), "Al", *r, **dm)
    for i, (uu, vv) in enumerate((((-263, -222), (-180, 0)), ((-263, -222), (3, 183)), ((-180, 0), (-263, -222)),
                                  ((3, 183), (-263, -222))), 1):
        m.box(f"mx17_m1_{i}", "MX17 M1 card", "readout", W(26.9, 33.5), U(*uu), vv, "FR4", *r, mass_kg=.0318,
              note="Bounding box; mass = 17.2 cm3 of FR4 from the CAD, without the cable plugs.", **dm)
    m.box("mx17_shv", "MX17 SHV box, printed", "readout", W(16.1, 37.1), U(-252, -203), (-280, -221), "PLA", *r,
          mass_kg=.0267, note="Bounding box; mass = 21.5 cm3 of printed plastic (CAD). Steel SHV connectors not included.", **dm)
    for i, (uu, vv) in enumerate(((-120, 227), (15, -227)), 1):
        m.cyl(f"mx17_gasfit_{i}", "MX17 gas fitting", "services", (F + 23, uu - s, vv), "v", 14, "SS", *r, r=6.5, **dm)

    # ---------------------------------------------------------------- SiPM wall, centred on the structure (u = 0)
    f, b = F + WALL_F, F + WALL_F + WALL_D
    dw = dict(dates=("2026-07-01" if a == "B" else D1, None))
    ax = 0 if a in "BD" else 2
    q = [p for p in mech if p["side"] == SIDE[a]]
    n = 0
    for p in q:
        if p["name"].startswith("piastrino"): continue
        lo, hi = np.array(p["lo_al"]), np.array(p["hi_al"])
        nm = {"piastra1 (strip)": "SiPM wall front plate strip, Al 2 mm", "piastra2": "SiPM wall back plate, Al 2 mm",
              "Staffa9": "SiPM wall side bar, Al"}.get(p["name"], "SiPM wall end bar, Al")
        n += 1
        add(f"wall_al_{n}_{a}", f"{nm}, arm {a}", det, "box", (lo + hi) / 2, "Al", "drawing", "CADA", 1, 3, size=hi - lo,
            mass_kg=round(p["mass_g"] / 1000, 4), note="Mass is that of the CAD solid with its holes."
            + (" The CAD wall is 29.5 mm deep; the notebook (NB2) measured 35 mm over the container."
               if "back" in nm else ""), **dw)
    m.box("wall_bars", "SiPM wall scintillator, 20 bars of 25 x 3 x 500 mm", det, (F + 126, F + 129), (-250, 250), (-250, 250),
          "plastic_scint", "measured", "SIM", 1, 3, note="Bars 1-16 from the -u side are read out, 17-20 are not. "
          "Placed in the middle of the measured 35 mm container; the CAD has them 5 mm closer to the beam and a 26 mm pitch.", **dw)
    for e, vv in (("top", (252.9, 254.5)), ("bot", (-254.5, -252.9))):
        m.box(f"wall_sipm_{e}", "SiPM boards, 10 in a row", "readout", (F + 123, F + 132),
              (-259.7, 259.7), vv, "FR4", "drawing", "CADA", 1, 4, note="Ten boards of 51.4 mm on a 52 mm pitch, drawn as one "
              "strip. Printed supports and cables not included.", **dw)
    m.box("wall_wrap_f", "SiPM wall black foil, front", det, (f - .4, f - .2), (-284, 284), (-310, 310), "plastic", "guess",
          "photos 0707, 0709", None, 3, note="Black foil and tape seen in the photos; 0.2 mm is an assumed thickness.", **dw)
    m.box("wall_wrap_b", "SiPM wall black foil, back", det, (b - .2, b), (-284, 284), (-310, 310), "plastic", "guess",
          "photos 0707, 0709", None, 3, note="Black foil and tape seen in the photos; 0.2 mm is an assumed thickness. "
          "Placed at the measured container back (NB2 b).", **dw)

    # ---------------------------------------------------------------- plastic paddles, centred on the module axis
    pf = b + GAP_PL[a]; pc = pf + .22 + 10
    dp = dict(dates=(D1, None))
    pnote = "Before the evening of 14 July the paddles stood behind the liquid cells (photo 0714_142714149); that earlier depth was not measured."
    for i, u0 in enumerate((-101.72 - s, 101.72 - s), 1):
        t = f"plastic{i}"
        m.box(f"{t}_bar", f"Plastic paddle {i}, 200 x 300 x 20 mm", det, (pc - 10, pc + 10), (u0 - 100, u0 + 100), (-150, 150),
              "plastic_scint", "measured", "NB2 c (depth), SIM (size, 3 mm between paddles)", 5, 3,
              note="Thickness: 20 mm nominal, 24 mm on the drawing, 25 mm in the survey with wrapping. " + pnote, **dp)
        m.plate(f"{t}_taper", f"Plastic paddle {i}, tapered end", det, pc - 10, 20,
                [(u0 - 100, 150), (u0 + 100, 150), (u0 + 19, 332), (u0 - 19, 332)], "plastic", "drawing",
                "paletta_e_supportoPM.pdf (300 + 181.97 mm)", 5, 5, density=1.1, note="The STEP file has the paddle and its "
                "taper as one solid. Whether the taper scintillates is not known; the simulation has only the 300 mm.", **dp)
        m.cyl(f"{t}_neck", f"Plastic paddle {i}, PMT neck", det, (pc, u0, 376), "v", 88, "plastic", "drawing",
              "paletta_e_supportoPM.pdf (dia 37, 88 mm)", 2, 5, r=18.5, note="Printed tube with the light guide and "
              "the front of the PMT inside, drawn solid.", **dp)
        m.cyl(f"{t}_pmt", f"Plastic paddle {i}, PMT XP2982 housing", det, (pc, u0, 466.5), "v", 93, "plastic", "drawing",
              "paletta_e_supportoPM.stp (dia 67 / 61, 93 mm)", 2, 5, shape="tube", r_in=30.5, r_out=33.5,
              note="Printed housing. PMT and base inside: mass not known, not included.", **dp)

    # ---------------------------------------------------------------- liquid cell, centred on the structure
    lf = b + GAP_LS[a]; lc = lf + 10.6
    hor = a in "AD"
    L = "v" if not hor else "u"                                   # direction of the neck
    cu, cv = LS_U[a], LS_V[a]
    dl = dict(dates=(DLS, None))
    r = ("measured", "NB1, NB2 f (place); LS X17.step via SIM (shape)", 1, 3)
    ln = "Two cells were mounted on 13 July and two on 14 July; which arms came first is not recorded."
    def rng(along, across):                                      # (range along the neck axis, range across) -> u, v
        al, ac = (cu, cv) if hor else (cv, cu)
        A_, C_ = (al + along[0], al + along[1]), (ac + across[0], ac + across[1])
        return (A_, C_) if hor else (C_, A_)
    T = 29.3                                                      # mean liquid thickness, see note
    HA, HC = 225.3, 225.6                                         # half sizes along / across the neck (STEP 450.6 / 451.2)
    m.box("ls_liquid", "Liquid scintillator, slab", det, (lc - T / 2, lc + T / 2), *rng((-HA + 1.3, HA - 1.3), (-HC + 2.6, HC - 2.6)),
          "liquid_scint", *r, density=.86, note="Mean thickness that gives 6.5 L in the whole cell. In reality 16 mm at the edge "
          "and about 41 mm in the middle, because the can swelled. The fill of 6.5 L is from the run report; the handling "
          "procedure says 4 L. " + ln, **dl)
    for e, w0 in (("f", lc - T / 2 - 2.6), ("b", lc + T / 2)):
        m.box(f"ls_can_{e}", "Liquid cell wall, carbon fibre 2.6 mm", det, (w0, w0 + 2.6), *rng((-HA, HA), (-HC, HC)),
              "carbon_fibre", *r, note="Drawn flat at the mean position of the swollen face; the flat edge of the can is "
              f"{lf - w0 if e == 'f' else w0 + 2.6 - lf - 21.2:.0f} mm further in.", **dl)
    for e, al, ac in (("1", (-HA, -HA + 1.3), (-HC, HC)), ("2", (-HA + 1.3, HA), (-HC, -HC + 2.6)), ("3", (-HA + 1.3, HA), (HC - 2.6, HC))):
        m.box(f"ls_edge_{e}", "Liquid cell edge, carbon fibre", det, (lc - 10.6, lc + 10.6), *rng(al, ac), "carbon_fibre", *r, **dl)
    al0, ac0 = (cu, cv) if hor else (cv, cu)
    tr = [(ac0 - HC, al0 + HA), (ac0 + HC, al0 + HA), (ac0 + 25, al0 + HA + 90), (ac0 - 25, al0 + HA + 90)]
    ti = [(ac0 - HC + 10, al0 + HA), (ac0 + HC - 10, al0 + HA), (ac0 + 22.4, al0 + HA + 90), (ac0 - 22.4, al0 + HA + 90)]
    if hor: tr, ti = ([(y, x) for x, y in q_] for q_ in (tr, ti))
    m.plate("ls_funnel", "Liquid in the funnel of the cell", det, lc - 12.5, 25, ti, "liquid_scint", *r, density=.86,
            note="The funnel goes from the 16 mm slab to the round neck; drawn 25 mm thick, the mean.", **dl)
    for e, w0 in (("f", lc - 15.1), ("b", lc + 12.5)):
        m.plate(f"ls_funnel_can_{e}", "Funnel wall, carbon fibre", det, w0, 2.6, tr, "carbon_fibre", *r, **dl)
    def along(x, off=0): return (lc, al0 + HA + x, ac0 + off) if hor else (lc, ac0 + off, al0 + HA + x)
    m.cyl("ls_neck", "Liquid cell neck, carbon fibre", det, along(90 + 64.85), L, 129.7, "carbon_fibre", *r, shape="tube",
          r_in=22.4, r_out=25., **dl)
    m.cyl("ls_neck_liquid", "Liquid in the neck, up to the PMT window", det, along(90 + 32.4), L, 64.8, "liquid_scint", *r,
          r=22.4, density=.86, **dl)
    m.cyl("ls_pmt", "Liquid cell PMT", det, along(90 + 64.85 + 57.5), L, 115, "glass", "guess", "SIM; photo 0717_090359234",
          2, 10, r=22., mass_kg=.1, note="Diameter 44 mm fits the bore, model unknown, half inserted (assumed). The photo "
          "gives the end of the assembly at 493 mm on arm A, the model 501 mm. Mass of 0.1 kg is a guess. The steel rods and end plates are not included.", **dl)
    m.cyl("ls_neckring", "White clamp ring on the neck", det, along(105.7), L, 31, "plastic", "photo", "P17", 5, 15, shape="tube",
          r_in=25., r_out=40., note="White plastic, inferred from the colour.", **dl)
    bu, bv = ((389, 214) if hor else (cu + 121, 415))
    m.box("ls_bottle", "Expansion bottle in aluminium foil", det, (lc - 30, lc + 50), (bu - 55, bu + 55), (bv - 85, bv + 85), "plastic",
          "photo", "P17 (A), 0717_090050496 (B)" if a in "AB" else "assumed like " + ("A" if a == "D" else "B"), 15, 25 if a in "AB" else 40,
          density=None, mass_kg=.1, note="110 to 127 mm wide and 170 mm high from the photos; depth of 80 mm assumed. Empty mass of 0.1 kg is a guess. "
          "The amount of liquid inside is not known and is not included.", **dl)
    # 3D-printed clamps: 60 x 61.5 x 50 mm, 83.5 cm3 each (assembly of scintillators.stp)
    cs = "assembly of scintillators.stp (size); P17 and 0717_090050496 (place)"
    g = "structure"
    for i, (uu, vv) in enumerate(((-129, -212), (126, -212), (cu - 240, -60), (cu - 240, 80)), 1):
        dv, du = (30.75, 30) if i < 3 else (30, 30.75)
        m.box(f"ls_clamp_{i}", "Printed clamp of the liquid cell", g, (lc - 25, lc + 25), (uu - du, uu + du), (vv - dv, vv + dv), "PLA",
              "photo" if a in "AB" else "guess", cs, 1, 15, mass_kg=.1035, note="Bounding box of a slotted block, so it overlaps the cell "
              "edge it holds. Mass = 83.5 cm3 of solid PLA (type of plastic and filling not known)."
              + ("" if a in "AB" else " Place assumed like arms A and B."), **dl)
    # ---------------------------------------------------------------- Bosch 30x30 holder
    hs = "P17, 0717_090050496; lengths from offer OC26-0450"
    hn = "Seen on A and B; the other two arms are assumed the same. " if a in "CD" else ""
    k = dict(dates=(D1, None))
    c4 = "photo" if a in "AB" else "guess"
    for i, (uu, vv) in enumerate(((-317, 285), (317, 285), (-317, -257), (317, -257)), 1):
        m.box(f"hold_w_{i}", "Holder profile outward, 200 mm", g, (332, 532), (uu - 15, uu + 15), (vv - 15, vv + 15), "Al", c4, hs, 5, 10,
              mass_kg=.18, note=hn + "30 x 30 slot 8, 0.9 kg/m; drawn as a full square.", **k)
    # top of the lower bar: 6.8 cm above the bottom of the 62 cm enclosure (NB1) -> v = -242; P17 gives -227 to -254 +-15
    for i, (w0, vv, nn) in enumerate(((lc - 15, -257, "lower, carries the liquid clamps"), (pc - 15, -167, "carries the plastics"),
                                      (pc + 14, 261, "upper, holds the plastics' necks")), 1):
        m.box(f"hold_u_{i}", f"Holder profile across, 600 mm, {nn}", g, (w0, w0 + 30), (-300, 300), (vv - 15, vv + 15), "Al",
              c4 if i != 1 else "measured", hs if i != 1 else "NB1 (height, marked 'double-check' in SIM); P17", 5, 15 if i != 1 else 5,
              mass_kg=.54, note=hn + "30 x 30 slot 8, 0.9 kg/m.", **k)
    for i, uu in enumerate((-285, 285), 1):
        m.box(f"hold_s_{i}", "Holder profile, short vertical, 200 mm", g, (pc - 15, pc + 15), (uu - 15, uu + 15), (-242, -182), "Al",
              "guess", hs, 5, 40, mass_kg=.18, note=hn + "Short uprights at the lower corners are visible, their exact place is not. "
              "Mass is that of a 200 mm piece; drawn only between the two bars.", **k)
    m.box("hold_v_1", "Holder profile, vertical, 800 mm", g, (510, 540), (-278, -248), (-310, 490), "Al", c4, hs, 5, 15,
          mass_kg=.72, note=hn + "Carries the side clamps. Eight 800 mm pieces were ordered; only one per arm is identified in the photos.", **k)
    # ---------------------------------------------------------------- INFN boards on aluminium plates
    ms = "BA" if a == "A" else "assumed like arm A (0714, 0717 and 0810 photos show the same kind of plate)"
    for e, u0, v0, hh, ww in (("top", 0, 394, 64, 406), ("mid", 51 if a == "A" else 0, -480, 71, 392)):
        m.box(f"infn_plate_{e}", "Al plate for the SiPM boards", "readout", (332.5, 337.5), (u0 - ww / 2, u0 + ww / 2), (v0 - hh / 2, v0 + hh / 2),
              "Al", "photo" if a == "A" else "guess", ms, 5, 8 if a == "A" else 60, note="Thickness of 5 mm assumed. "
              + ("On 17 July the upper plate of arm A stood about 120 mm further to +u and 20 mm higher." if a == "A" and e == "top" else ""), dates=(D0, None))
        for j in (1,) if e == "top" else (1, 2):
            c0 = u0 + (0 if e == "top" else (-90, 90)[j - 1])
            m.box(f"infn_board_{e}_{j}", "INFN SiPM gamma-flash recovery board", "readout", (347, 349), (c0 - 51, c0 + 51), (v0 - 40, v0 + 40),
                  "FR4", "photo" if a == "A" else "guess", "P17, 0717_090359234, 0810_071929667", 8, 30, note="102 x 81 mm from the photo; 2 mm assumed. "
                  "Components and coax cables not included.", **dw)

# -------------------------------------------------------------------- black corner brackets (CADA): 8 L plates of 10 mm
br = [p for p in mech if p["name"].startswith("Staffa5")]
for sx in (1, -1):
    for sz in (1, -1):
        for lev in (1, -1):
            q = [p for p in br if np.sign(p["lo_al"][0] + p["hi_al"][0]) == sx and np.sign(p["lo_al"][2] + p["hi_al"][2]) == sz
                 and np.sign(p["lo_al"][1]) == lev]
            g_ = unary_union([sbox(p["lo_al"][0] - .4, p["lo_al"][2] - .4, p["hi_al"][0] + .4, p["hi_al"][2] + .4) for p in q])
            g_ = max(g_.geoms, key=lambda x: x.area) if g_.geom_type == "MultiPolygon" else g_
            cn = {(1, 1): "DA", (1, -1): "DC", (-1, 1): "BA", (-1, -1): "BC"}[sx, sz]
            add(f"bracket_{'top' if lev > 0 else 'bot'}_{cn}", f"Black corner bracket {cn}, {'upper' if lev > 0 else 'lower'}", "structure", "prism",
                (0, min(p["lo_al"][1] for p in q), 0), "Al", "drawing", "CADA; photo 0702_WA0003", 1, 5, h=10.,
                poly=[[round(x, 1), round(z, 1)] for x, z in list(g_.exterior.coords)[:-1]], mass_kg=round(sum(p["mass_g"] for p in q) / 1000, 3),
                note="Black in the photos: anodised aluminium or plastic is not known, the CAD table assumes aluminium.", dates=(D0, None))

# -------------------------------------------------------------------- outer frame, 30x30 profile (BA)
S, PW = 332., 30.
FS, FN = "BA; WB: 9.7 cm from the window face to the inner side of the frame, 301.5 mm on A", "30 x 30 slot 8, 0.9 kg/m, drawn as a full square. "
CN = "The Oct 2025 CAD has 55 x 55 mm posts of 783 mm; the photos show 30 x 30 mm posts of 1222 mm."
fd = dict(dates=(D0, None))
for sx in (1, -1):
    for sz in (1, -1):
        cn = {(1, 1): "DA", (1, -1): "DC", (-1, 1): "BA", (-1, -1): "BC"}[sx, sz]
        add(f"frame_post_{cn}", f"Frame post {cn}", "structure", "box", (sx * (S - 15), (386 - 836) / 2, sz * (S - 15)), "Al", "photo", FS, 8, 3,
            FN + CN, size=(30, 1222, 30), mass_kg=round(1.222 * kgm, 3), **fd)
for lev, y1, e in (("top", 386, 3), ("mid", -426, 10), ("low", -806, 6)):
    for a in "ABCD":
        Arm(a).box(f"frame_{lev}", f"Frame bar, {lev} square", "structure", (S - 30, S), (-302, 302), (y1 - 30, y1), "Al", "photo", FS, 2, e,
                   mass_kg=round(.604 * kgm, 3), note=FN, **fd)
for n, x in (("B", -322), ("D", 318)):
    add(f"frame_base_{n}", f"Base profile east-west, side {n}", "structure", "box", (x, -857, -30), "Al", "photo", "BA", 40, 12,
        "Width 41.7 +- 2.4 mm, so 40 or 45 mm; height of 42 mm assumed equal. Runs between the two long north-south profiles. "
        "Mass per metre not known: 1.7 kg/m assumed.", size=(42, 42, 1382), mass_kg=round(1.382 * 1.7, 2), **fd)
add("frame_long_E", "Long base profile north-south, east side", "structure", "box", (-150, -881, 684), "Al", "photo", "BA", 300, 15,
    "Inner side at z = +661 +- 9 mm. Double-height profile, about 45 x 90 mm. Seen from x = -809 to beyond +335 mm; its ends "
    "and its link to the room columns are not measured, so the length is a guess. Mass assumed 3 kg/m.", size=(1400, 90, 45), mass_kg=4.2, **fd)
add("frame_long_W", "Long base profile north-south, west side", "structure", "box", (150, -881, -743), "Al", "guess", "0701_094517324", 300, 60,
    "A second long profile is visible on the west side. Place from one photo only, size assumed equal to the east one.",
    size=(1400, 90, 45), mass_kg=4.2, **fd)

# -------------------------------------------------------------------- 3He capsule: profiles r(z) from SIM, nose at -z
AL = [(-35, 0), (-34, 3.8), (-31, 7.21), (-27, 9.375), (-21, 10.6), (21, 10.6), (27, 9.375), (31, 7.206), (35, 4.708), (39, 3.621), (51, 3.5)]
GAS = [(-29.5, 0), (-28, 6), (-24, 9.165), (-20, 10), (20, 10), (24, 9.165), (28, 6.3), (32, 3.66), (36, 1.97), (40, 1.03), (50.7, .75)]
CF = [(z if z > -35 else -35.9, r_ + .9 if z > -35 else 0) for z, r_ in AL]
C0, dv = np.array([-12.2, -35., -5.7]), np.array([-.082, 1, .097]); dv /= np.linalg.norm(dv)   # SIM --capsule-pose (tracks)
c_ = math.asin(-dv[0]); a_ = math.atan2(dv[2], dv[1])
Rc = np.array([[1, 0, 0], [0, math.cos(a_), -math.sin(a_)], [0, math.sin(a_), math.cos(a_)]]) @ \
    np.array([[math.cos(c_), -math.sin(c_), 0], [math.sin(c_), math.cos(c_), 0], [0, 0, 1]])
assert np.allclose(Rc @ Y, dv)
CS = "SIM (shape, He3Target); pose from the n_TOF tracks (--capsule-pose)"
DHE = ("2026-07-15", "2026-08-10")
at = lambda prof, z: float(np.interp(z, *zip(*prof)))
def lathe(id, name, mat, out, inn, rho, note):
    zs = sorted({z for z, _ in out} | ({z for z, _ in inn if out[0][0] < z < out[-1][0]} if inn else set()))
    for i, (z0, z1) in enumerate(zip(zs, zs[1:]), 1):
        k = {}
        if inn:
            ri = [at(inn, z) if inn[0][0] <= z <= inn[-1][0] else 0 for z in (z0, z1)]
            if max(ri) > 0: k = dict(r1_in=round(ri[0], 3), r2_in=round(ri[1], 3))
        add(f"{id}_{i}", name, "detector", "cone", C0 + dv * (z0 + z1) / 2, mat, "measured", CS, .5, 5, note, R=Rc, dates=DHE, density=rho,
            r1=round(at(out, z0), 3), r2=round(at(out, z1), 3), h=round(z1 - z0, 3), **k)
pn = "Position across the beam is good to a few mm; the height is known to 30-40 mm only. The axis leans by 7 degrees. "
lathe("capsule_cfrp", "He-3 capsule, carbon-fibre wrap", "carbon_fibre", CF, AL, None, pn)
lathe("capsule_al", "He-3 capsule, aluminium shell and valve stem", "Al", AL, GAS, None, pn)
lathe("capsule_gas", "He-3 gas, 500 bar", "He3", GAS, None, .0627, pn + "62.7 mg/cm3 is the Geant4 value; the gauge read 504.8 bar on 14 July.")
top = C0 + dv * 51
hx = np.array([-5., 468., 10.])
ls = "0722_081100684; scale = chamber frames, 6 px rms"
add("he3_gauge", "Steel hexagonal body in the capsule's gas line (pressure transducer)", "services", "cyl", hx, "SS", "photo", ls, 15, 70,
    "Lies on the line of sight through (-5, 479, 13) and (-19, 410, -65). Its height assumes that it hangs above the capsule. "
    "Length of 80 mm assumed. Steel inferred from its look; drawn solid.", dates=DHE, r=17., h=80.)
lo, hi = top, hx - 40 * Y
dd = hi - lo; Lg = np.linalg.norm(dd); dd /= Lg
a_ = math.atan2(dd[2], dd[1]); c_ = math.asin(-dd[0])
Rl = np.array([[1, 0, 0], [0, math.cos(a_), -math.sin(a_)], [0, math.sin(a_), math.cos(a_)]]) @ \
    np.array([[math.cos(c_), -math.sin(c_), 0], [math.sin(c_), math.cos(c_), 0], [0, 0, 1]])
add("he3_capillary", "Steel capillary to the capsule", "services", "cyl", (lo + hi) / 2, "SS", "photo", ls, 1, 60,
    "Drawn straight. In the photo it makes two loops of roughly 100 mm above the capsule. Diameter of 3 mm assumed. "
    "The black strings that hold the capsule are not drawn.", R=Rl, dates=DHE, r=1.5, h=round(Lg, 1))
add("target_b4c", "B4C disc, 2.5 mm, on the pipe flange", "detector", "cyl", (-10, -530, -10), "mixed", "photo",
    "ntof_b4c_target/README.md (2.5 mm); 0714_180726382 (diameter = 0.436 of the flange, 272 mm)", 15, 40,
    "Lay on the flange of the beam pipe, held by an aluminium arm. Height = that of the flange, triangulated from 0701_094514086 and "
    "0702_WA0003 (see SETUP.md). The B4C analysis assumed the capsule's height.", dates=("2026-07-14", "2026-07-15"), r=59., h=2.5, density=2.52)

if __name__ == "__main__":
    ids = [p["id"] for p in P]; assert len(ids) == len(set(ids))
    (H / "setup.json").write_text(json.dumps(P, indent=1))
    print(len(P), "parts ->", H / "setup.json")
