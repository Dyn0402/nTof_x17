#!/usr/bin/env python3
"""EAR2 room objects measured on the campaign photos -> parts/photo_room.json (format: SCHEMA.md).

Numbers come from the joint camera fit described in research/PHOTOS_ROOM.md. Coordinates are mm, +y up, +x north,
+z east, origin = centre of the chamber apertures on the beam axis. Bare walls, floor, door and roof are in fluka.json.
The set-up (chambers, ring frame, base profiles, support beams) is in setup.json, and the pile and the lower pipe are elsewhere.
"""
import json, os

FLOOR = -1510          # floor level, PHOTOS_FLOOR.md; this fit alone gives -1546 +- 50
D0, D1 = "2026-06-29", "2026-08-10"
P = []


def add(id, name, group, shape, pos, material, conf, serr, perr, source, note=None, density=None, rot=None, frm=None, to=None, **dim):
    p = dict(id="photo_" + id, name=name, group=group, shape=shape, **dim, pos=pos, material=material, density=density,
             confidence=conf, size_err_mm=serr, pos_err_mm=perr, source=source)
    if rot: p["rot"] = rot
    if frm: p["date_from"] = frm
    if to: p["date_to"] = to
    if note: p["note"] = note
    P.append(p)


def box(x0, x1, y0, y1, z0, z1):
    """size and centre from the limits"""
    return dict(size=[x1 - x0, y1 - y0, z1 - z0], pos=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2])


UP = "0810_072329293, 0810_072330385, 0810_072331838"
# ---------------------------------------------------------------- the three columns
TOP = 2430             # top of the columns: SE 2430 +-17, NE 2500 +-58, W about 2500 (fit); one value used
PL = 20                # plate thickness: ASSUMED, only its edge is visible
FILL = "The profile is hollow. Density 0.95 = 35 % of solid Al, ASSUMED: section and mass per metre not known."
# SE: plate face x = -807 +-5, z 570..777 (fit); back of the profile x = -998 +-8 (fit)
# NE: mirror image of SE. Own fit x = 914 +-52, z 530..762; the mirrored model falls on the column in 5 photos
# W: plate face z = -1012 +-19, x -104..109 (fit); depth not seen, taken equal to SE (193 mm)
for tag, pl, pr, src, perr in (
        ("se", (-807 - PL, -807, 570, 777), (-998, -807 - PL, 570, 777), "0707_073318604, 0701_094517324, 0810_073843910", 15),
        ("ne", (807, 807 + PL, 570, 777), (807 + PL, 998, 570, 777), "0707_073314942, 0810_072329293, 0810_073843910", 40),
        ("w", (-104, 109, -1012 - PL, -1012), (-104, 109, -1205, -1012 - PL), "0707_073318604, 0810_072331838", 25)):
    N = tag.upper()
    add(f"col_{tag}_plate", f"Column {N}: plate with the hole grid, facing the beam", "structure", "box", material="Al", conf="photo",
        serr=10, perr=perr, source=src, density=2.7,
        note="207-213 mm wide. Thickness 20 mm ASSUMED. Holes not drawn (they remove a few per cent). Al inferred from its look.",
        **box(pl[0], pl[1], FLOOR + 20, TOP, pl[2], pl[3]))
    add(f"col_{tag}_profile", f"Column {N}: grooved Al profile behind the plate", "structure", "box", material="Al", conf="photo",
        serr=20, perr=perr, source=src, density=0.95, note=FILL, **box(pr[0], pr[1], FLOOR + 20, TOP, pr[2], pr[3]))
# base of SE: corners on the floor at (-1173, 902), (-644, 907), (-1163, 430) -> 530 x 475
add("col_se_base", "Column SE: base plate with levelling bolts and gussets", "structure", "box", [-908, FLOOR + 10, 666], "Al", "photo", 40, 40,
    "0810_073843910, 0707_073318604", "Thickness 20 mm assumed. Gussets not drawn.", 2.7, size=[530, 20, 475])
add("col_ne_base", "Column NE: base plate", "structure", "box", [908, FLOOR + 10, 666], "Al", "guess", 40, 60,
    "0810_073843910", "Seen, but not measured. Mirror image of SE.", 2.7, size=[530, 20, 475])
add("col_w_base", "Column W: base plate", "structure", "box", [2, FLOOR + 10, -1108], "Al", "guess", 60, 80,
    "desktop photo of 29 June", "Seen, but not measured. Size of SE.", 2.7, size=[475, 20, 530])
# top frame: N-S profile behind the W column, ends x -866 and +915, underside y 1950, top y 2150 (z = -1110..-1200)
add("top_ns", "Top frame: large N-S profile at the W column", "structure", "box", material="Al", conf="photo", serr=30, perr=70, source=UP,
    density=0.95, note="200 mm high. Depth 90 mm assumed. z is weak (+-70). " + FILL, **box(-866, 915, 1950, 2150, -1270, -1180))
# E-W profiles: brackets at (-774, 1974, -1124), (847, 1977, -1127) and at NE (861, 2027, 532)
for tag, x in (("s", -830), ("n", 850)):
    add(f"top_ew_{tag}", f"Top frame: E-W profile, {'south' if tag == 's' else 'north'} side", "structure", "box", material="Al", conf="photo",
        serr=30, perr=50, source=UP, density=0.95, note="About 90 mm square. " + FILL, **box(x - 45, x + 45, 1980, 2070, -1180, 570))
# ---------------------------------------------------------------- lifting gear in front of the W column
LF = "0810_071932041 (pose turned by 90 deg, see PHOTOS_ROOM.md), 0717_090034150, 0717_090044738"
add("lift_block", "Rusty block on the vertical profile at the W column", "structure", "box", [0, 50, -923], "Fe", "photo", 20, 50, LF,
    "116 mm (z) x 120 mm (y) measured, x assumed equal. Steel inferred from the rust. 13 kg if solid. Purpose not known.", 7.87, size=[120, 120, 116])
add("lift_tube", "Vertical metal tube above the block", "structure", "tube", [0, 1210, -928], "Al", "photo", 10, 60, LF,
    "Outer diameter 42 mm. Wall 3 mm and upper end (y 2300) assumed.", 2.7, r_in=18, r_out=21, h=2180)
add("lift_profile", "Vertical profile marked 970", "structure", "box", [0, -405, -841], "Al", "photo", 10, 50, LF,
    "Top at y = 80, width 53 mm. Length 970 mm from the hand-written mark. Density for 1.9 kg/m, a typical value, assumed.", 0.75, size=[50, 970, 50])
add("hoist", "Yellow hand chain hoist on the W column", "structure", "box", [0, 2330, -930], "Fe", "guess", 50, 150, "0810_073848370",
    "Size and density assumed. The chain hangs in front of the column down to the beam height.", 3, size=[150, 200, 120])
# ---------------------------------------------------------------- upper beam pipe
PI = UP + "; axis within 10 mm of the beam axis"
IS = "Diameter equal to the standard ISO-F DN200 flange (285 mm)."
add("pipe_up_window_flange", "Upper pipe: bottom flange pair with window", "beamline", "tube", [0, 1105, 0], "Al", "photo", 5, 15, PI,
    IS + " Thickness 25 mm assumed. FLUKA has the window at y = 1260.", 2.7, r_in=95, r_out=142.5, h=25)
add("pipe_up_window", "Upper pipe: window foil", "beamline", "cyl", [0, 1093, 0], "plastic", "guess", None, 15, PI,
    "Reddish-brown foil. Kapton inferred from its colour, thickness 0.1 mm assumed. FLUKA has 0.1 mm Al.", 1.42, r=95, h=0.1)
add("pipe_up_wide", "Upper pipe: last section, with the pump port", "beamline", "tube", [0, 1267, 0], "Al", "photo", 6, 15, PI,
    "Outer diameter 197 +-5 mm. Wall 5 mm from FLUKA.", 2.7, r_in=93.5, r_out=98.5, h=300)
for i, y in enumerate((1430, 1527, 1637, 1747)):      # fitted flange heights, +-7
    add(f"pipe_up_flange{i+1}", f"Upper pipe: flange pair {i+1}", "beamline", "tube", [0, y, 0], "Al", "photo", 5, 15, PI,
        IS + " Thickness 25 mm assumed.", 2.7, r_in=98.5, r_out=142.5, h=25)
add("pipe_up_mid", "Upper pipe: short spools and pipe up to the bellows", "beamline", "tube", [0, 1711, 0], "Al", "photo", 6, 15, PI,
    "Outer diameter 197 +-5 mm. Wall 5 mm from FLUKA.", 2.7, r_in=93.5, r_out=98.5, h=588)
add("pipe_up_flange_s", "Upper pipe: flange below the bellows", "beamline", "tube", [0, 2005, 0], "Al", "photo", 8, 15, PI, IS, 2.7, r_in=98.5, r_out=142.5, h=25)
add("pipe_up_bellows", "Upper pipe: bellows with tie rods", "beamline", "tube", [0, 2163, 0], "SS", "photo", 15, 20, PI,
    "Steel inferred. Wall 0.5 mm assumed. Tie rods not drawn.", 7.9, r_in=99.5, r_out=100, h=290)
add("pipe_up_flange_b", "Upper pipe: large flange", "beamline", "tube", [0, 2320, 0], "Al", "photo", 6, 20, PI,
    "427 +-3 mm, equal to the standard ISO-F DN320 flange (425 mm). Thickness 25 mm assumed.", 2.7, r_in=100, r_out=212.5, h=25)
add("pipe_up_top", "Upper pipe: wide section to the ceiling", "beamline", "tube", [0, 3143, 0], "Al", "photo", 20, 100, PI,
    "Outer diameter 320-340 mm in the photo; 330 mm and the 6.5 mm wall are from FLUKA (fluka_pipe_wide). Upper end = ceiling at floor + 5500.",
    2.7, r_in=158.5, r_out=165, h=1621)
add("ceiling_plate", "Octagonal plate at the ceiling", "beamline", "tube", [0, FLOOR + 5500 - 10, 0], "Al", "photo", 60, 150, "0810_072329293",
    "Drawn round. 1020-1100 mm across. Height taken from the 5.50 m hall height, since the photo gives y = 4360 +-150. Thickness 20 mm assumed. Al inferred.",
    2.7, r_in=165, r_out=530, h=20)
add("pipe_up_port", "Upper pipe: pump port towards the north", "beamline", "tube", [190, 1254, 22], "SS", "photo", 15, 30, UP,
    "The hose goes on to the north wall. Wall thickness assumed.", 7.9, rot=[0, 0, 90], r_in=18, r_out=20, h=190)
add("target_panel", "Hanging plate with the target gas valves and a blue bottle", "services", "box", [130, 2750, 40], "Al", "photo", 60, 150, UP,
    "Hangs on a chain next to the pipe. On 10 August it was taken down. We do not know since when it hung there.", 1.0, frm="2026-07-15", to=D1,
    size=[150, 550, 60])
# ---------------------------------------------------------------- services on walls and ceiling
# crane: bracket tip (1977, 2985, -1928); beam underside (1819, 3455, -2131); 3643..3726 upper edge at x = 1850
add("crane_beam", "Blue crane beam, E-W, on the north side", "services", "box", [1850, 3590, 950], "Fe", "photo", 60, 150,
    UP + ", 0810_073848370", "Seen from z = -2400 to +2200. Continued to the east wall (assumed). Density for an I beam (15 % fill) assumed. A second beam on the south side was not seen.",
    1.2, size=[150, 270, 6700])
add("duct", "Ventilation duct along the west wall", "services", "tube", [-995, 2550, -1950], "Fe", "photo", 60, 150, UP,
    "Galvanised sheet, 1 mm assumed. North end at x = +1860. South end not seen, continued to the south wall.", 7.87, rot=[0, 0, 90],
    r_in=204, r_out=205, h=5710)
TR = "Density 0.8 stands for a ladder with about 20 kg/m of tray and cables (assumed)."
for i, y in enumerate((1102, 1305, 1465)):             # upper edges, +-30
    add(f"tray_w{i+1}", f"Cable tray {i+1}, west wall", "services", "box", [-1100, y - 30, -2130], "Fe", "photo", 80, 100, UP,
        "Outer edge at z = -1930 to -2030. " + TR, 0.8, size=[5400, 60, 400])
    add(f"tray_n{i+1}", f"Cable tray {i+1}, north wall", "services", "box", [1930, y - 30, 1000], "Fe", "photo", 80, 150, UP + ", 0810_073843910",
        "Continues the west tray around the corner. " + TR, 0.8, size=[400, 60, 5900])
add("wire_tray", "Wire basket with the red, blue and brown cables", "services", "box", [950, 1000, -1900], "Cu", "guess", 80, 200, UP,
    "Runs from the W column to the blue patch frame. Position partly guessed, density assumed.", 1.0, size=[1700, 60, 200])
for tag, pos, size in (("w1", [-2070, 1446, -1800], [1200, 90, 150]), ("w2", [380, 1420, -1800], [1200, 90, 150]),
                       ("n1", [1650, 1500, -370], [150, 90, 1200]), ("n2", [1700, 1600, 2350], [150, 90, 1200])):
    add(f"lamp_{tag}", "Fluorescent lamp on the trays", "services", "box", pos, "plastic", "photo", 100, 150, UP, "Length 1200 mm assumed.", 0.2, size=size)
# panel corners at z = -2360: x 219..913, y 115..-344
add("gas_panel", "Gas panel (black and red, isobutane), west wall", "services", "box", [566, -115, -2360], "Al", "photo", 30, 50, "0810_072340927, 0708_165113952",
    "Al box with fittings below it not drawn. Density assumed.", 0.6, size=[694, 460, 60])
# frame: (1810, 364, -1308), (1810, 350, -780), foot at y -1290
add("blue_frame", "Blue steel frame with the patch panel and cable bundle", "readout", "box", [1810, -465, -1044], "Fe", "photo", 40, 60,
    "0701_094514086, 0810_072331838", "About 370 mm from the north wall, on blue brackets. Density assumed.", 0.5, size=[60, 1640, 528])
add("leak_detector", "Pump cart with red and orange lamps", "services", "box", [930, FLOOR + 350, -2050], "Fe", "photo", 100, 100, "0714_142726690, 0810_072340927",
    "Position from the point cloud (y -840 to -930 at the lamps). Size and density assumed.", 0.6, size=[350, 700, 450])
add("white_pump", "White pump on red plastic, north side", "services", "box", [1770, FLOOR + 160, -690], "Fe", "photo", 80, 80, "0701_094514086, 0810_072340927",
    "Position from the point cloud. Size and density assumed.", 2.0, size=[450, 320, 280])
add("floor_sheet", "Al sheets on the floor, west side", "furniture", "box", [-800, FLOOR + 1, -1900], "Al", "photo", 400, 300,
    "0708_165113952, PXL_20260629_153439078", "Outline and 2 mm thickness guessed.", 2.7, size=[4400, 2, 950])
# ---------------------------------------------------------------- electronics
add("rack", "Blue DREAM rack", "readout", "box", [-920, (FLOOR - 483) / 2, -163], "Fe", "photo", 40, 40, "0707_073318604, 0701_094517324, 0810_073843910",
    "Footprint 451 x 658 mm, top at y = -483. Same place from 29 June to 10 August, 09:38; about 150 mm further south on 10 August. 100 kg assumed.", 0.32,
    size=[451, FLOOR * -1 - 483, 658], to=D1)
add("rack_top", "Instruments on the rack (scope, supplies)", "readout", "box", [-920, -383, -163], "Al", "photo", 60, 100, "0714_142714149, 0810_073843910",
    "Density assumed.", 0.5, size=[420, 200, 450], frm="2026-07-14", to=D1)
# stand: 1405 high; 29 June foot at x -3122, z -1249..-1656; 14 July plate corners (-1243,-509), (-769,-436), (-648,-756)
for tag, x, z, a, b in (("old", -3330, -1450, D0, "2026-07-13"), ("new", -945, -632, "2026-07-14", D1)):
    s = "PXL_20260629_153439078, 0707_073318604" if tag == "old" else "0714_142714149, 0717_090105779, 0723_080251836"
    n = "Al plates on four black tubes; materials inferred. " + ("Moved between 7 and 14 July." if tag == "new" else "In the south-west corner.")
    for k, y in (("top", -155), ("mid", -790), ("low", -1500)):
        add(f"stand_{tag}_{k}", f"Stand with black pillars, {k} plate", "furniture", "box", [x, y, z], "Al", "photo", 50, 100, s, n + " Thickness 20 mm assumed.", 2.7,
            size=[480, 20, 400], frm=a, to=b)
    for i, (dx, dz) in enumerate(((-170, -140), (-170, 140), (170, -140), (170, 140))):
        add(f"stand_{tag}_leg{i}", "Stand, black tube", "furniture", "tube", [x + dx, -828, z + dz], "Fe", "photo", 15, 100, s,
            "Diameter about 70 mm. Steel and 3 mm wall assumed.", 7.87, r_in=32, r_out=35, h=1325, frm=a, to=b)
for k, y in (("top", 5), ("mid", -630)):
    add(f"nim_{k}", "NIM/HV crate on the stand", "readout", "box", [-945, y, -632], "Al", "photo", 50, 100, "0714_142714149, 0723_080251836, 0810_072343175",
        "Standard NIM crate size assumed. Density assumed.", 0.5, size=[450, 280, 440], frm="2026-07-14", to=D1)
# ---------------------------------------------------------------- spill trays under the arms
# D: inner edge 365 from the beam, width 560, top y = -620; A: outer edge at 690 +-50, width 557 at the same height
for arm, pos, size in (("a", [0, 530], [560, 335]), ("b", [-530, 0], [335, 560]), ("c", [0, -530], [560, 335]), ("d", [530, 0], [335, 560])):
    own = arm in "ad"
    add(f"spill_{arm}_grate", f"Spill tray {arm.upper()}: yellow grate", "shielding_floor", "box", [pos[0], -640, pos[1]], "PE", "photo" if own else "guess", 60, 60 if own else 100,
        "0810_071940926, 0810_073843910", "Protection against a leak of the liquids, not a shield. PE inferred. " + ("" if own else "Seen, position by symmetry."),
        0.35, size=[size[0], 40, size[1]], frm="2026-07-14", to=D1)
    add(f"spill_{arm}_tub", f"Spill tray {arm.upper()}: black tub, bottom", "shielding_floor", "box", [pos[0], -778, pos[1]], "PE", "photo" if own else "guess", 60, 60 if own else 100,
        "0810_071940926, 0810_073843910", "5 mm assumed. Side walls not drawn. Rests on the support beams.", 0.95, size=[size[0], 5, size[1]], frm="2026-07-14", to=D1)
# ---------------------------------------------------------------- objects along the walls
add("yellow_cylinder", "Long cylinder under yellow mats, on steel feet", "furniture", "cyl", [1850, -1050, 3050], "mixed", "photo", 100, 200, "0810_073843910, 0717_090049294",
    "West end at z = 2300. Length 1500 mm guessed. Content not known. The mats look like lead blankets, which is not verified.", None, rot=[90, 0, 0], r=200, h=1500)
add("white_drums", "White conical drums on black pallets, NE corner", "furniture", "cone", [1500, FLOOR + 600, 3600], "PE", "guess", 250, 400, "0810_091300525",
    "Drawn as one cone. PE inferred from the look. Solid or hollow not known, so the density is null.", None, r1=500, r2=300, h=900)
add("sector_plates", "Large perforated Al sector plate leaning on the east wall", "furniture", "tube", [-2400, -900, 3850], "Al", "guess", 300, 500, "0723_080251836, 0810_091300525",
    "Drawn as a disc. Diameter about 1.2 m and thickness 15 mm guessed.", 2.7, rot=[90, 0, 0], r_in=250, r_out=600, h=15)
add("ring_frame", "Ring frame with rods, SW corner", "furniture", "tube", [-2700, -780, -2150], "Al", "photo", 150, 400, "PXL_20260629_153439078, 0701_094517324",
    "Diameter about 1.3 m. Leans on the west wall. Ring section 40 x 10 mm assumed. Rods not drawn.", 2.7, rot=[90, 0, 0], r_in=610, r_out=650, h=10)
# table tops: y -841 +-40 (z 263..1243), y -650 +-40 (z -834..194), near x = -3300..-3400
add("table_1", "Table with pink cover, south wall", "furniture", "box", [-3550, -825, 750], "SS", "photo", 60, 150, "PXL_20260629_153439078",
    "705 mm above the floor of this fit. Depth and top thickness assumed.", 1.0, size=[600, 30, 980])
add("table_2", "Trolley with pink cover, south wall", "furniture", "box", [-3600, -665, -320], "Fe", "photo", 60, 200, "PXL_20260629_153439078, 0723_080251836",
    "Only the top is drawn.", 1.0, size=[500, 30, 1030])

assert len({p["id"] for p in P}) == len(P)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photo_room.json")
json.dump(P, open(out, "w"), indent=1)
print(len(P), "parts ->", out)
