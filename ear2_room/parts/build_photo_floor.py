#!/usr/bin/env python3
"""EAR2: lower beam pipe, vacuum parts and shielding pile below the chambers -> parts/photo_floor.json (format: SCHEMA.md).

Numbers come from the joint camera fit described in research/PHOTOS_FLOOR.md. Coordinates are mm, +y up, +x north, +z east,
origin = station centre. Two epochs: before the lead removal of 4 August 2026 (date_to 2026-08-03) and after it (date_from 2026-08-04).
Confidence "photo" = position read in a fitted photo. "guess" = seen, but size or place assumed (the note says what), or hidden.
Hanging spill trays and hall floor are in photo_room.json, the support frame and the capsule in setup.json.
"""
import json, math, os

BEF, AFT = dict(date_to="2026-08-03"), dict(date_from="2026-08-04")
P = []
AX, AZ = 0.7, -15.7      # pipe axis from the flange circles, +-4 and +-7
DISC = -1445             # top of the Li-PE floor disc, +-8. Hall floor in the same fit: -1510 +-10
L1, L2, L3, L4 = DISC + 50, DISC + 100, DISC + 150, DISC + 200     # tops of the green layers. Slab thickness 50 mm: measured
JB, KU, HA, IA, NJ, DJ, AJ = ("0707_162848536", "0810_073846167", "0804_070906233", "0804_070913644", "0629_154854544",
                              "0707_073318604", "0707_164447075")


def add(id, name, group, shape, pos, material, conf, serr, perr, source, note=None, density=None, when=None, **dim):
    p = dict(id="pf_" + id, name=name, group=group, shape=shape, **dim, pos=[round(v, 1) for v in pos], material=material,
             density=density, confidence=conf, size_err_mm=serr, pos_err_mm=perr, source=source, **(when or {}))
    if note: p["note"] = note
    P.append(p)


def tube(id, name, y0, y1, ri, ro, mat, conf, serr, perr, src, note=None, x=AX, z=AZ, group="beamline", when=None, density=None):
    add(id, name, group, "tube", [x, (y0 + y1) / 2, z], mat, conf, serr, perr, src, note, density, when, r_in=ri, r_out=ro, h=y1 - y0)


def slab(id, name, poly, top, t, mat, conf, serr, perr, src, note=None, when=None, group="shielding_floor", density=None):
    """flat piece from its corners seen from above and the height of its top"""
    add(id, name, group, "prism", [0, top - t, 0], mat, conf, serr, perr, src, note, density, when,
        poly=[[round(a), round(b)] for a, b in poly], h=t)


def quad(cx, cz, L, W, yaw):
    """rectangle L x W; yaw = angle of the long side from +x towards +z"""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [(cx + a * c - b * s, cz + a * s + b * c) for a, b in ((-L/2, -W/2), (L/2, -W/2), (L/2, W/2), (-L/2, W/2))]


def rect(x0, x1, z0, z1): return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def rod(id, name, a, b, ri, ro, mat, conf, serr, perr, src, note=None, group="services", density=None, when=None):
    d = [q - p for p, q in zip(a, b)]; L = math.hypot(*d); d = [v / L for v in d]
    add(id, name, group, "tube", [(p + q) / 2 for p, q in zip(a, b)], mat, conf, serr, perr, src, note, density, when,
        r_in=ri, r_out=ro, h=round(L, 1), rot=[round(math.degrees(math.atan2(d[2], d[1])), 2), 0, round(-math.degrees(math.asin(d[0])), 2)])


DRAW = "INTC-P-587-ADD-2 p. 13 (section drawing, scale from its 450 mm dimension)"
# ================================================================ beam pipe, from the bottom up
tube("lipe_disc", "White Li-PE disc in the floor (4 sectors)", DISC - 110, DISC, 100, 600, "PE_Li", "photo", 20, 15, f"{HA}, {AJ}; radius: talks",
     "Top measured (+-8). Radius 600 = design, agrees with the photos. The disc stands 65 mm above the hall floor. "
     "Thickness 110 is NOT visible: the sources give 100, 110 and 220. Centre (25, 20) +-15 from its edge in the photos, 43 mm beside the pipe axis. Hole radius 100 is close to FLUKA (97), hidden.", x=25, z=20)
tube("pipe_foot", "Pipe below the lowest flange (bellows, valve)", -1510, -1303, 50, 60, "SS", "guess", 20, 20, DRAW,
     "Hidden under the pile. Smooth tube with the FLUKA radii in place of the bellows and valve of the drawing.")
tube("pipe_low_flange", "Lowest pipe flange", -1303, -1283, 60, 143, "SS", "drawing", 5, 20, DRAW,
     "Hidden. Height = visible joint at -887 minus 406 mm on the drawing.")
tube("lipe_ring", "White Li-PE ring round the pipe foot", -1250, -1150, 106, 157.5, "PE_Li", "photo", 10, 20, f"{HA}, {IA}; size: talks",
     "Only the front of the white piece is visible, top edge -1147. The size (diameter 315, height 100) comes from the talks. "
     "The talks give -1275 to -1175 for it, 25 mm lower. Extra white pieces around it cannot be separated.")
tube("pipe_low", "Lower beam pipe", -1283, -901, 100.5, 104.5, "SS", "photo", 2, 7, f"{JB}, {HA}, {IA} (silhouettes)",
     "Outer radius 105 +-2 (drawing 100.5, FLUKA 97). Wall 4 mm assumed. Steel inferred from the look; FLUKA has Al. "
     "Hidden below -1150. A step in the surface is visible at -1066 and -1113.")
tube("joint_low", "Flange pair pipe / chamber", -901, -872, 105, 143, "SS", "photo", 3, 6, "joint -887 +-5 from 7 circles")
tube("chamber", "Vacuum chamber (beam-monitor chamber)", -872, -577, 106.5, 109.5, "SS", "drawing", 3, 7, DRAW + "; " + JB,
     "Outer diameter 219 from the drawing, falls on the photos. Wall 3 mm assumed. Port holes not cut out. The monitor inside is not known.")
rod("chamber_port_n", "Chamber: large blank port, north", [109, -722, -5], [182, -722, -5], 86, 90, "SS", "photo", 10, 10, JB,
    "Radius from the drawing.", "beamline")
rod("chamber_blank_n", "Chamber: blank flange of the north port", [170, -722, -5], [182, -722, -5], 0, 86, "SS", "photo", 10, 10, JB,
    "Face at x = 174 to 182. Thickness 12 mm assumed.", "beamline")
rod("chamber_port_w", "Chamber: port with claw clamps, west", [0, -718, -125], [0, -718, -200], 47, 57, "SS", "photo", 10, 15, JB, None, "beamline")
rod("chamber_port_s", "Chamber: port, south", [-109, -735, -16], [-184, -735, -16], 47, 57, "SS", "photo", 10, 20, AJ, None, "beamline")
rod("chamber_port_e", "Chamber: small port with cap, east", [-13, -719, 94], [-13, -719, 145], 0, 28, "SS", "photo", 8, 6, AJ,
    "Drawn solid. The inside is not visible.", "beamline", density=3.0)
tube("joint_top", "Top flange pair of the chamber", -577, -546, 82, 144, "SS", "photo", 3, 6, "joint -557, upper face -546 +-6",
     "This is the top flange of the pipe: 963 mm above the hall floor, 345 mm below the aperture of the chambers.")
tube("window_flange", "Window flange on the top flange", -546, -508, 33, 82, "SS", "photo", 4, 6, "0710_154212949, 0810_072338902; joint -523",
     "Radius of the hole 33 mm from the photo of 10 July.")
add("window", "Exit window (foil)", "beamline", "cyl", [AX, -523, AZ], "mylar", "guess", None, 10, "0722_081059546",
    "A window has to be there, and its material and thickness are not readable. 0.1 mm assumed.", r=33, h=0.1)
tube("cap_green", "Green plastic cap on the window neck ('Protection sample holder')", -508, -475, 0, 40, "plastic", "photo", 8, 10,
     "0701 photos", "Drawn solid at 1/3 density. Gone on 7 July (only photos of 29 June to 1 July show it).", when=dict(date_to="2026-07-06"), density=0.35)
tube("window_neck", "Raised ring on the window flange, orange film under it", -508, -485, 28, 39, "Al", "photo", 5, 10, "0722_081059546, 0810_072338902",
     "Absent on 10 July, present on 22 July and 10 August. First day unknown (after the target of 14 July). Height assumed. "
     "A small square object is visible inside and is not identified.", when=dict(date_from="2026-07-15"))
slab("target_plate", "Dark square plate that holds a round disc, on the window flange", quad(20, -5, 150, 145, 30), -470, 3, "carbon_fibre", "photo", 15, 25,
     "0714_180724002, 0714_180728884", "Only on the evening of 14 July. Material from its woven look.", group="beamline",
     when=dict(date_from="2026-07-14", date_to="2026-07-14"))
add("target_disc", "Grey disc on the plate (B4C according to the logbook)", "beamline", "cyl", [20, -468, -5], "mixed", "photo", 10, 25,
    "0714_180728884", "Diameter 120 from the flange scale, thickness 3 mm assumed. Taken out on 15 July.", density=2.5,
    when=dict(date_from="2026-07-14", date_to="2026-07-14"), r=60, h=3)
# lead in the pipe: from the drawing only
tube("pb_stack", "Lead collimator in the pipe: 9 blocks of 50 mm", -1271, -821, 20, 80, "Pb", "drawing", 5, 20, DRAW,
     "NOT visible in any photo. The drawing and the talks have it as the standard set-up. Several loose rings of the same size lie on the pile, "
     "so it has to be checked that the stack was complete during our run.")

# ================================================================ green slabs (5 % borated PE)
G = "Green = 5 % borated PE (Athens talk, slide 14). Slab taken as 600 x 400 x 50; "
def green(id, name, poly, top, conf, perr, src, note, when=None):
    slab("bpe_" + id, name, poly, top, 50, "PE_B5", conf, 60, perr, src, G + note, when)
green("e1", "Green slab E, layer 1", rect(-13, 587, 175, 575), L1, "photo", 15, f"{HA}, {AJ}, {JB}", "front edge and south end measured, depth hidden.")
green("e2", "Green slab E, layer 2", rect(3, 603, 193, 593), L2, "photo", 15, f"{HA}, {AJ}, {JB}", "front edge and south end measured, depth hidden.")
def turned(cx, cz, ux, uz, L, W):   # corner, direction of the side of length L, other side towards the left (-uz, ux)*W
    return [(cx, cz), (cx + L*ux, cz + L*uz), (cx + L*ux - W*uz, cz + L*uz + W*ux), (cx - W*uz, cz + W*ux)]
green("se3", "Green slab SE, layer 3", [(-342, 658), (-27, 412), (-396, -61), (-711, 185)], L3, "photo", 20, HA, "two corners measured.")
green("se2", "Green slab SE, layer 2", rect(-440, -40, -72, 528), L2, "photo", 40, HA, "only the corner at (-40, 528) measured.")
green("se1", "Green slab SE, layer 1", rect(-460, -60, -90, 510), L1, "guess", 60, AJ, "mostly hidden. It fills the gap down to the disc.")
green("sw1", "Green slab SW, layer 1", [(-524, -618), (-44, -258), (-298, 82), (-778, -278)], L1, "photo", 25, NJ, "west side measured on 29 June.")
green("w1", "Green slab W, layer 1", rect(-180, 160, -700, -300), L1, "guess", 80, f"{NJ}, {IA}", "only a short piece of the edge visible.")
green("w2", "Green slab W, layer 2", rect(-180, 160, -640, -240), L2, "guess", 80, IA, "hidden. It carries the plates on the west side.")
for i, (top, xe) in enumerate(((L1, 565), (L2, 575), (L3, 565)), 1):
    green(f"n{i}", f"Green slab N, layer {i}", rect(xe - 400, xe, -485, 115), top, "photo" if i > 1 else "guess", 50, f"{IA}, {JB}",
          "north edge read in August. In July a brown plate covers it." if i > 1 else "hidden. The edge at (550, -359) belongs to this layer.")
green("n4", "Green slab N, layer 4, under the brown plate", rect(180, 588, -132, 115), L4, "photo", 25, IA,
      "north edge and height measured, the depth is cut to what the other pieces leave free.", AFT)
slab("c3", "White block marked C3", rect(30, 340, 455, 557), -1284, 62, "PE_B5", "photo", 4, 8, f"{HA}, {AJ}, {KU}",
     "310 x 62 x 101 mm, all sides measured. The boron content is open: 5 % or 1.5 % according to the talks.")

# ================================================================ dark rings
RN = ("Outer diameter 163, bore 44, height 48, two tapped holes, engraved 'No 9' and '45' (one ring). Same size as the blocks of the lead collimator, "
      "so lead is very likely, but the material is inferred. 10.6 kg each.")
def ring(id, x, top, z, perr, src, when=None, conf="photo", extra=""):
    tube("ring_" + id, "Loose dark ring " + id, top - 48, top, 21.8, 81.5, "Pb", conf, 2, perr, src, RN + extra, x, z, "shielding_floor", when)
ring("pin_july", 245, -1236, 494, 15, JB, BEF, extra=" It has a pin in one hole.")
ring("pin_aug", 66, -1236, 418, 15, f"{HA}, {KU}", AFT, extra=" It has a pin in one hole. Moved along the C3 block since July.")
ring("2", 414, -1292, 512, 15, f"{JB}, {KU}, {HA}")
ring("3", 571, -1290, 512, 20, f"{JB}, {KU}")
ring("n_july", 310, -1188, 177, 15, f"{JB}, {AJ}", BEF)
ring("n_aug", 326, -1195, -6, 10, IA, AFT)
ring("s_june", -434, -1198, -27, 30, NJ, BEF, extra=" Seen on 29 June, not visible in the July photos.")
ring("sw_june", -511, -1345, -415, 25, NJ, BEF, extra=" Seen on 29 June, not visible in the July photos.")
ring("w_june", -306, -1245, -395, 40, NJ, BEF, extra=" Tilted, drawn flat. Seen on 29 June, not visible in the July photos.")
ring("w_aug", -300, -1160, -420, 80, "0804_070921122", AFT, extra=" On a white block. Position poor.")
ring("sw_aug", -520, -1345, -520, 80, "0804_070921122", AFT, extra=" On the green slab. Position poor.")

# ================================================================ bare grey slabs, there on 7 July and gone on 4 August
GR = "Bare grey slab, lead inferred. Visible on 7 July, gone on 4 August: one of the slabs that were probably taken out. "
slab("pb_a", "Grey slab A on the C3 block", rect(-20, 190, 172, 545), -1240, 44, "Pb", "photo", 8, 10, f"{AJ}, {DJ}, {JB}", GR + "210 x 373 x 44 measured.", BEF)
slab("pb_b", "Grey slab B in film, under the white brick", rect(195, 405, -260, 113), -1200, 40, "Pb", "guess", 60, 30, JB,
     GR + "Seen: 320 mm of its north edge. Size of slab A assumed.", BEF)
slab("pb_c", "Grey slab C among the pink bricks", rect(-120, 90, -560, -187), -1240, 44, "Pb", "guess", 80, 60, JB,
     GR + "Only 150-200 mm visible. Size of slab A assumed.", BEF)
slab("pb_d", "Grey slab D in film, south of the pipe", quad(-330, -90, 373, 210, 118), -1230, 40, "Pb", "guess", 80, 50, NJ,
     "In film, label CR-169409. Seen on 29 June between bricks. Size of slab A assumed. Whether it left on 4 August is not visible.", BEF)

# ================================================================ plates in brown plastic
BR = "Plate wrapped in brown plastic. Lead inferred from its place in the pile, content not visible. "
def brown(id, name, poly, top, t, conf, perr, src, note="", when=None):
    slab("brown_" + id, "Brown plate " + name, poly, top, t, "Pb", conf, 20, perr, src, BR + note, when)
TH = "Thickness from the visible edge, wrapping included."
brown("t_july", "N, with masking tape", [(646, 183), (685, -223), (414, -253), (373, 86)], -1240, 40, "photo", 15, JB, TH, BEF)
brown("t_aug", "N, with masking tape", rect(210, 610, -105, 170), -1213, 32, "photo", 30, IA, TH + " South end hidden: length of July (400) kept.", AFT)
brown("m_july", "under the isobutane monitor", [(507, 472), (368, 471), (180, 440), (200, 175), (386, 157), (511, 188)], -1245, 30, "photo", 20, JB,
      TH + " South part hidden, extent from August.", BEF)
brown("m_aug", "under the isobutane monitor", [(202, 494), (462, 445), (440, 180), (185, 215)], -1245, 30, "photo", 30, f"{HA}, {KU}", TH, AFT)
brown("se_july", "SE, large, no tape", [(-635, 496), (-261, 621), (-141, 264), (-482, 135)], -1245, 30, "photo", 25, f"{DJ}, {NJ}", "Thickness 30 assumed.", BEF)
brown("s_june", "S, folded", [(-677, 167), (-619, 283), (-500, 125), (-545, -40)], -1262, 30, "guess", 50, NJ, "Tilted. Only partly visible.", BEF)
brown("sw_june", "SW, with tape", [(-650, -292), (-529, -2), (-254, -128), (-400, -392)], -1250, 30, "photo", 40, NJ, "Thickness 30 assumed.", BEF)
brown("se1_aug", "SE, lower", [(-367, 414), (-165, 360), (-250, 100), (-450, 155)], -1262, 33, "photo", 25, HA, TH + " Back edge hidden.", AFT)
brown("se2_aug", "SE, upper", [(-370, 323), (-481, 65), (-184, -25), (-158, 269)], -1228, 33, "photo", 20, HA, TH, AFT)
brown("w_aug", "W, with tape", [(265, -581), (-60, -610), (-80, -330), (245, -300)], -1285, 40, "photo", 60, f"{IA}, 0804_070921122",
      "North-west corner measured, size assumed. A plate at the same place is partly visible on 7 July.")
for i, q in enumerate(([(-504, 406), (-468, 382), (-553, 64), (-617, 87)], [(-445, 394), (-382, 376), (-499, 51), (-554, 54)]), 1):
    slab(f"grey_bar{i}", f"Narrow grey plate with tape {i}, SE", q, -1262, 33, "Pb", "photo", 10, 25, HA, "330 x 55-65 mm. Lead inferred from the colour.", AFT)

# ================================================================ wrapped and painted bricks
PK = "Brick in pink and brown plastic. Lead inferred (talks: 'Pb bricks'). Size 200 x 100 x 50 is the ASSUMED standard size. "
def pink(id, x, z, yaw, top, perr, src, when=None, note="", L=200, W=100, t=50, conf="guess"):
    slab("pink_" + id, "Wrapped brick " + id, quad(x, z, L, W, yaw), top, t, "Pb", conf, 30, perr, src, PK + note, when)
pink("e1", 0, 215, 80, -1190, 40, f"{HA}, {AJ}"); pink("e2", 115, 215, 80, -1190, 40, f"{HA}, {AJ}"); pink("e3", 60, 200, 5, -1138, 40, f"{HA}, {AJ}")
slab("pink_se_aug", "Wrapped brick SE front", [(-242, 475), (-43, 429), (-63, 321), (-267, 377)], -1245, 50, "Pb", "photo", 10, 10, HA,
     "All corners measured: 204 x 105 x 50. This supports the standard brick size used for the others. Lead inferred.", AFT)
pink("se_july", -138, 448, 50, -1195, 40, DJ, BEF, "Visible part 90 x 80 mm.")
pink("n1", 230, -65, -25, -1150, 40, JB, BEF); pink("nw1", 123, -243, -40, -1190, 40, JB, BEF)
pink("nw2", 30, -350, 60, -1190, 50, JB, BEF); pink("nw3", 56, -467, 85, -1190, 50, JB, BEF); pink("w1", 170, -530, 30, -1190, 50, JB, BEF)
pink("nw4", 262, -375, 75, -1150, 50, JB, BEF, "Red tape.")
pink("sw1", -205, -305, 110, -1190, 50, NJ, BEF, "Label."); pink("sw2", -130, -435, 100, -1190, 50, NJ, BEF); pink("sw3", -270, -475, 0, -1190, 60, NJ, BEF)
pink("sw4", -425, -410, 100, -1190, 60, NJ, BEF); pink("s1", -263, -85, 108, -1180, 50, NJ, BEF); pink("s2", -245, 85, 40, -1190, 50, NJ, BEF)
pink("n2_aug", 355, 108, 20, -1163, 30, IA, AFT, "Label with bar code."); pink("n3_aug", 240, -165, 55, -1163, 40, IA, AFT)
pink("stand_aug", -100, 320, -5, -1130, 30, HA, AFT, "Stands on its end beside the metal sheet.", L=95, W=55, t=130)
pink("sw_lump_aug", -380, -260, 10, -1120, 60, f"{HA}, {IA}", AFT, "Lump of about 150 x 150 x 100, probably several bricks.", L=150, W=150, t=100)
pink("s_stand_aug", -195, -195, 20, -1080, 60, HA, AFT, "Stands on its end.", L=100, W=60, t=150)
slab("grey_bar3", "Grey bar with tape on the white ring", rect(-55, 134, 110, 155), -1104, 43, "Pb", "photo", 15, 20, f"{HA}, {AJ}",
     "190 mm visible, depth 45 assumed. Lead inferred from the colour. Present in July and August.")
pink("nwcube_aug", 360, -295, 20, -1160, 40, IA, AFT, "Lump of about 150 x 150 x 100, probably several bricks.", L=150, W=150, t=100)
UNK = "Paint only, material not known: lead assumed. "
slab("white_brick_july", "White painted brick", [(421, -110), (319, -279), (247, -224), (346, -56)], -1145, 55, "Pb", "photo", 8, 15, JB,
     UNK + "195 x 90 x 55 measured.", BEF)
slab("white_brick_aug", "White painted brick, against the pipe", [(327, -81), (189, -30), (119, -234), (257, -285)], -1100, 55, "Pb", "photo", 20, 40, IA,
     UNK + "Tilted, drawn flat.", AFT, density=7.2)
slab("green_brick_july", "Dark green painted brick, N of the pipe", quad(130, -140, 200, 100, 125), -1095, 50, "Pb", "guess", 40, 40, JB, UNK + "Standard size assumed.", BEF)
slab("green_brick_aug", "Dark green painted brick marked 'ISR ES'", quad(400, -148, 200, 100, -15), -1165, 50, "Pb", "guess", 30, 40, IA, UNK + "Standard size assumed.", AFT)
slab("green_box_aug", "Long dark green block, NW", quad(365, -500, 230, 100, 80), -1240, 55, "Pb", "guess", 60, 50, IA, UNK + "Only one end visible.", AFT)

# ================================================================ vacuum and gas items on the pile
rod("pump_line", "Pumping line: tee pieces and clamps on the pipe foot", [104, -1088, 22], [455, -1056, 165], 17, 24, "SS", "photo", 6, 15, f"{HA}, {IA}, {JB}",
    "Clamp positions triangulated. Tube size KF40 assumed, clamps smeared over the length.")
rod("pump_valve", "Hand valve on the pumping line", [160, -1086, 48], [142, -1096, 234], 0, 28, "SS", "photo", 10, 15, f"{HA}, {AJ}, {JB}", "Drawn solid, density assumed.", density=2.5)
rod("pump_gauge", "Vacuum gauge on the pumping line", [280, -1075, 95], [239, -1166, 348], 0, 20, "SS", "photo", 10, 20, f"{HA}, {AJ}", "Drawn solid, density assumed.", density=2.5)
H = [(455, -1056, 165), (570, -1095, 145), (665, -1230, 105), (725, -1400, 60), (780, -1480, -40), (1150, -1480, -120)]
for i in range(5):
    rod(f"hose{i+1}", f"Steel bellows hose to the pump, piece {i+1}", H[i], H[i+1], 24, 25.2, "SS", "photo" if i < 3 else "guess", 4, 30 if i < 3 else 150,
        f"{JB}, {IA}", "Corrugated: 1.2 mm effective wall assumed." + (" Beyond this the hose leaves towards the north." if i == 4 else ""))
slab("gasmon_base", "Isobutane monitor SGDGA-01649: Al base plate", [(293, 324), (362, 492), (478, 414), (409, 246)], -1231, 4, "Al", "photo", 6, 8, f"{HA}, {JB}",
     None, group="services")
add("gasmon_post", "Isobutane monitor: galvanised post", "services", "box", [390, -1080, 375], "Fe", "photo", 10, 20, f"{HA}, {JB}",
    "Angle profile drawn as a flat bar, 5 mm thick (assumed).", size=[45, 300, 5])
rod("gasmon_head", "Isobutane monitor: head", [405, -985, 380], [480, -1012, 425], 0, 55, "mixed", "photo", 15, 15, f"{JB}, {AJ}", "Density assumed.", density=1.8)
slab("sheet", "Bent metal sheet beside the pipe, on edge", [(-83, 90), (-46, 420), (-44, 420), (-81, 90)], -870, 420, "Al", "photo", 60, 25, f"{AJ}, {HA}",
     "Runs from the frame down to the pile. Al and 2 mm assumed. A second bent part is not drawn.", group="structure")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photo_floor.json")
json.dump(P, open(out, "w"), indent=1)


def mass(p):
    v = {"box": lambda: math.prod(p["size"]), "cyl": lambda: math.pi*p["r"]**2*p["h"], "tube": lambda: math.pi*(p["r_out"]**2-p["r_in"]**2)*p["h"],
         "prism": lambda: p["h"]*abs(sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(p["poly"], p["poly"][1:]+p["poly"][:1])))/2}[p["shape"]]()
    return v/1e6*(p["density"] or {"Pb": 11.35, "PE_B5": .95, "PE_Li": .95, "SS": 8, "Al": 2.7, "Fe": 7.87}.get(p["material"], 1))


if __name__ == "__main__":
    print(len(P), "parts")
    for nm, day in (("before 2026-07-20", "2026-07-20"), ("after 2026-08-05", "2026-08-05")):
        S = {}
        for p in P:
            if p.get("date_from", "0") <= day <= p.get("date_to", "9"):
                k = p["material"] + ("" if p["material"] not in ("Pb", "PE_B5") else " " + p["id"].split("_")[1])
                S[k] = S.get(k, 0) + mass(p)
        print(nm, {k: round(v, 1) for k, v in sorted(S.items())})
