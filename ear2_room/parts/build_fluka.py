#!/usr/bin/env python3
"""EAR2 from the second collimator to the beam dump, from n_TOF's own FLUKA geometry -> parts/fluka.json.

    ../../.venv/bin/python build_fluka.py          (writes fluka.json next to this file; see research/FLUKA.md)

Source: /eos/experiment/ntof/simul/simulation/ntof.inp (27 Jul 2022, the newest FLUKA input; its EAR2 hall is identical in
bkg_EAR2/ntof.inp of 5 Apr 2022 and no_mod_EAR2/ntof.inp of 11 Feb 2022). Names in the comments are FLUKA bodies/regions.
All input numbers are in cm: L = height above the spallation-target centre; hall coordinates (e, s) are measured from the
beam axis, e = towards the east wall (FLUKA hall-local x + 10.8), s = towards the door wall, south (hall-local z - 9.86).
"""
import json, math
from pathlib import Path

L_STATION = 1991.0      # height of our origin above the target centre [cm]; y = (L - L_STATION) * 10 mm. See FLUKA.md, "Heights"
#                         1991.0 puts the FLUKA floor (18.40 m) at y = -1510 mm, the height measured on the photos (PHOTOS_FLOOR.md; PHOTOS_ROOM.md has -1546 +- 50).
#                         It is a shift of the hall to our chambers, not a statement about the flight path.
HALL_BEARING_DEG = 0.0  # rotation of the hall about the beam, clockwise from above, against the model's +x "north".
#                         The aerial photo gives 1.2 deg against true north; 0 = "north" in the model is the hall's own north.
SIM = "simul/simulation/ntof.inp (2022-07-27)"
PLAN = "E. Chiaveri, INTC Oct 2013, slide 9 (floor plan), indico.cern.ch/event/276082"
WEISS = "C. Weiss et al., NIM A 799 (2015) 90"
P = []


def add(id, name, group, mat, src, conf="fluka", **k):
    P.append(dict(id=id, name=name, group=group, **{a: v for a, v in k.items() if a not in ("note", "rho", "perr", "serr")},
                  material=mat, density=k.get("rho"), confidence=conf, size_err_mm=k.get("serr"), pos_err_mm=k.get("perr"),
                  source=src, **({"note": k["note"]} if "note" in k else {})))


def Y(L): return round((L - L_STATION) * 10, 2)


def xz(e, s):
    """hall (east, south) in cm -> our (x north, z east) in mm"""
    x, z, a = -s * 10, e * 10, math.radians(HALL_BEARING_DEG)
    return [round(x * math.cos(a) - z * math.sin(a), 2), round(x * math.sin(a) + z * math.cos(a), 2)]


def ring(id, name, mat, L0, L1, r0, r1, src, group="beamline", **k):
    """tube round the beam axis; r0 = (bottom, top) makes the bore a cone"""
    pos, h = [0, round((Y(L0) + Y(L1)) / 2, 3), 0], round((L1 - L0) * 10, 3)
    if isinstance(r0, tuple):
        add(id, name, group, mat, src, shape="cone", r1=r1 * 10, r2=r1 * 10, r1_in=round(r0[0] * 10, 3), r2_in=round(r0[1] * 10, 3), h=h, pos=pos, **k)
    elif r0 == 0: add(id, name, group, mat, src, shape="cyl", r=r1 * 10, h=h, pos=pos, **k)
    else: add(id, name, group, mat, src, shape="tube", r_in=r0 * 10, r_out=r1 * 10, h=h, pos=pos, **k)


def rect(e0, e1, s0, s1): return [xz(e0, s0), xz(e1, s0), xz(e1, s1), xz(e0, s1)]
def circ(r, n=72): return [[round(10 * r * math.cos(2 * math.pi * i / n), 2), round(10 * r * math.sin(2 * math.pi * i / n), 2)] for i in range(n)]


def slab(id, name, mat, L0, L1, poly, src, group="room", holes=None, **k):
    if holes: k["holes"] = holes
    add(id, name, group, mat, src, shape="prism", poly=poly, h=round((L1 - L0) * 10, 2), pos=[0, Y(L0), 0], **k)


# ---------------------------------------------------------------- hall outline, relative to the beam axis [cm]
E_OUT, E_IN = 491.0, 441.0  # 2013 plan; FLUKA has 477.99, 427.99:    # box xmax 467.19, box2 xmax 417.19 (east wall 50 cm)
W_OUT, W_IN = -289.0, -239.0  # 2013 plan, photos -241; FLUKA has -302.01, -252.01:  # box xmin -312.81, box2 xmin -262.81 (west wall 50 cm)
N_OUT, N_IN = -269.40, -219.40    # box zmin -259.54, box2 zmin -209.54 (north wall 50 cm)
S_OUT = 500.60                    # yzp450 510.46 (outer face of the door wall)
S_IN = 380.60                     # inner end of body 'hole' (390.46). box2 zmax is 374.54, 15.9 cm further in: see note
FLOOR, SLAB0, CEIL, ROOF = 1840.0, 1800.0, 2390.0, 2468.0   # box2 ymin, xypm20, box2 ymax, xyp620
DOOR_E0, DOOR_E1, DOOR_TOP = 244.0, 414.0, 2080.0  # plan: opening 1700 wide, 14 cm from the east wall; height: 'hole' ymax

# ---------------------------------------------------------------- shaft and second collimator
def c2(L): return 3.454545 + (1.818182 - 3.454545) * (L - 1518.27) / 200    # TRC EA2COL
B0, B1 = (1.818182, 1.4090909), (1.4090909, 1.0)                            # TRC EA2ZI2, EA2ZI3
def b20(L): return 1.0 + 1.5 * (L - 1818.27) / 145                          # TRC body20 (opens again above the exit)
BORE = "FLUKA bore is a smooth cone to 20.0 mm at the exit. The real one is stepped and ends at 21.8 mm (" + WEISS + ", table 2)."
RB = dict(rho=2.0); BALL = dict(rho=8.03, note="4.8 mm steel spheres. FLUKA uses the density of solid steel; packed spheres are about 60 % of it.")
ring("fluka_vac_tube_al", "Vacuum tube below the collimator", "Al", 1500, 1518.27, 16.0, 16.5, SIM + ": E2TUBE19 (EA2ZIN/EA2ZOUT)", note="Cut at 15.00 m, continues down to the target.")
ring("fluka_balls_low", "Steel balls round the vacuum tube", "SS", 1500, 1518.27, 16.5, 40, SIM + ": EA2SH18 (EA2ZEX1)", **BALL)
ring("fluka_coll2_fe_core1", "Second collimator, iron core, lower metre", "Fe", 1518.27, 1618.27, (c2(1518.27), c2(1618.27)), 16, SIM + ": IRON3 (COLtub3, EA2COL)", rho=8.0, note="S235JR steel. " + BORE)
ring("fluka_coll2_fe_core2", "Second collimator, iron core, upper metre", "Fe", 1618.27, 1718.27, (c2(1618.27), c2(1718.27)), 16, SIM + ": IRON4", rho=8.0, note="S235JR steel. " + BORE)
ring("fluka_coll2_fe_out1", "Second collimator, iron sleeve, lower metre", "Fe", 1518.27, 1618.27, 16, 27, SIM + ": IRON1 (COLtub2)", rho=8.0)
ring("fluka_coll2_fe_out2", "Second collimator, iron sleeve, upper metre", "Fe", 1618.27, 1718.27, 16, 30, SIM + ": IRON2 (COLtub1)", rho=8.0)
ring("fluka_coll2_bpe_core1", "Second collimator, borated PE core", "PE_B5", 1718.27, 1768.27, B0, 16, SIM + ": POLYBOR2 (EA2ZI2)", rho=1.0, note="6 % boron by mass. " + BORE)
ring("fluka_coll2_bpe_core2", "Second collimator, borated PE core, exit half metre", "PE_B5", 1768.27, 1818.27, B1, 16, SIM + ": POLYBOR2, B4CCOL1 (EA2ZI3)", rho=1.0, note="The last 40 cm of the real core are B4C cylinders (" + WEISS + "); the FLUKA regions B4CCOL* are filled with borated PE. " + BORE)
ring("fluka_coll2_bpe_out", "Second collimator, borated PE sleeve", "PE_B5", 1718.27, 1818.27, 16, 30, SIM + ": POLYBOR1, B4CCOL2 (COLtub1)", rho=1.0)
ring("fluka_vessel1", "Collimator vessel, lower part", "Al", 1518.27, 1618.27, 27, 27.5, SIM + ": E2TUBE20 (EA2ZOUT2)", note="The paper gives a vessel of 680 mm outer diameter; FLUKA has 550 and 610 mm.")
ring("fluka_vessel_step", "Collimator vessel, step", "Al", 1617.77, 1618.27, 27.5, 30.5, SIM + ": E2TUBE26 (chicane4)")
ring("fluka_vessel2", "Collimator vessel, upper part", "Al", 1618.27, 1818.27, 30, 30.5, SIM + ": E2TUBE21, E2TUBE22 (EA2ZOUT3)")
ring("fluka_balls1", "Steel balls round the collimator, lower part", "SS", 1518.27, 1617.77, 27.5, 40, SIM + ": EA2SH20", **BALL)
ring("fluka_balls2", "Steel balls round the collimator, upper part", "SS", 1617.77, 1818.27, 30.5, 40, SIM + ": EA2SH20", **BALL)
ring("fluka_shaft_collar", "Concrete round the shaft top, under the floor plug", "concrete", 1800, 1818.27, 40, 50, SIM + ": walls (EA2ZEX3, EA2P184)", group="room", rho=2.35)

# ---------------------------------------------------------------- floor plug
ring("fluka_plug_bpe_disk", "Borated PE disk on the collimator exit", "PE_B5", 1818.27, 1823.27, (b20(1818.27), b20(1823.27)), 17.6, SIM + ": B4CCOL1 (body15)", group="shielding_floor", rho=1.0)
ring("fluka_plug_bpe_neck", "Borated PE plug inside the pipe foot", "PE_B5", 1823.27, 1830.27, (b20(1823.27), b20(1830.27)), 4.7, SIM + ": B4CCOL1 (body19)", group="shielding_floor", rho=1.0)
ring("fluka_plug_lead_ring", "Lead ring in the floor plug", "Pb", 1819.27, 1823.27, 17.6, 38.5, SIM + ": EA2SH1 (body25)", group="shielding_floor", rho=11.35)
ring("fluka_plug_lipe", "Lithiated PE floor plug", "PE_Li", 1823.27, 1846.27, 9.7, 49, SIM + ": REG2, B4CCOL3 (body6, body21)", group="shielding_floor", rho=1.06,
     note="Top 63 mm above the FLUKA floor. The paper speaks of 0.1 m thick plates; FLUKA has 0.23 m.")
ring("fluka_plug_lipe_in", "Lithiated PE between pipe foot and plug", "PE_Li", 1823.77, 1846.27, 6, 9.7, SIM + ": B4CCOL3 (pipeIN4, EA2P188)", group="shielding_floor", rho=1.06)

# ---------------------------------------------------------------- pipe in the hall (n_TOF's own configuration, NOT ours)
STD = "n_TOF's capture configuration of 2017-2022. Our pipe above the floor was different; check with the photos."
ring("fluka_pipe_foot_flange", "Pipe foot, flange", "Al", 1823.27, 1823.77, 5, 9.7, SIM + ": E2TUBE24 (pipeIN3, EA2P188)")
ring("fluka_pipe_foot", "Pipe foot through the plug", "Al", 1823.77, 1848.77, 5, 6, SIM + ": E2TUBE24 (pipeIN3, pipeIN4)")
ring("fluka_pipe_foot_top", "Pipe foot, upper flange", "Al", 1846.27, 1848.77, 6, 9.2, SIM + ": E2TUBE24 (EA2P193, EA2P192)")
ring("fluka_pipe_low", "Lower beam pipe", "Al", 1846.27, 1921.37, 9.2, 9.7, SIM + ": E2TUBE24 (pipeIN, pipeOUT)", note=STD)
ring("fluka_pipe_low_lead", "Lead insert in the lower pipe", "Pb", 1849.87, 1919.87, (b20(1849.87), b20(1919.87)), 8, SIM + ": REG1 (pipeIN5, body20)", rho=11.35, note=STD + " The paper has 0.12 m + 0.45 m of lead with a vacuum valve between.")
ring("fluka_pipe_low_cap", "Lower pipe, end plate", "Al", 1920.87, 1921.37, 5.1, 9.2, SIM + ": E2TUBE24 (EA2P197, EA2P198)", note=STD)
ring("fluka_pipe_low_neck", "Lower pipe, neck", "Al", 1921.37, 1923.27, 5.1, 5.6, SIM + ": E2TUBE24 (pipeIN1, pipeIN2, EA2P200)", note=STD)
ring("fluka_window_low", "Lower pipe window, 0.1 mm", "Al", 1923.27, 1923.28, 0, 5.6, SIM + ": Al100 (EA2P200, EA2P201)", note=STD)
ring("fluka_window_up", "Upper pipe window, 0.1 mm", "Al", 2075.99, 2076.0, 0, 5.6, SIM + ": Al200 (PipBunk9, PipBunk8)", note=STD)
ring("fluka_pipe_up_neck", "Upper pipe, neck", "Al", 2076, 2092, 5.1, 5.6, SIM + ": E2TUBE27 (pipeIN1, pipeIN2)", note=STD)
ring("fluka_pipe_up_cap", "Upper pipe, end plate", "Al", 2092, 2092.5, 5.1, 9.2, SIM + ": E2TUBE27 (PipBunk6, PipBunk7)", note=STD)
ring("fluka_pipe_up", "Upper beam pipe, narrow part", "Al", 2092, 2212.5, 9.2, 9.7, SIM + ": E2TUBE27 (pipeIN, pipeOUT)")
ring("fluka_pipe_up_flange", "Upper pipe, reducer flange", "Al", 2212, 2212.5, 9.7, 16.5, SIM + ": E2TUBE27 (PipBunk5, PipBunk1)")
ring("fluka_pipe_wide", "Upper beam pipe, wide part, through the roof into the dump", "Al", 2212.5, 2491, 15.85, 16.5, SIM + ": E2TUBE28 (PipBkIn, PipBkOUT)")
ring("fluka_roof_bpe", "Borated PE inside the pipe in the roof", "PE_B5", 2390, 2481, 7.5, 15.85, SIM + ": E2TUBE30 (Inlet)", rho=1.0)
ring("fluka_roof_bpe_cap", "Borated PE inside the pipe, end disk", "PE_B5", 2481, 2486, 0, 15.85, SIM + ": E2TUBE30 (PipBunk2)", rho=1.0, note="Vacuum gap 24.86-24.91 m above it (E2TUBE31); the paper has a 50 mm lead disk just below the last window.")

# ---------------------------------------------------------------- hall
slab("fluka_floor", "Hall floor slab, 40 cm", "concrete", SLAB0, FLOOR, rect(W_OUT, E_OUT, N_OUT, S_OUT), SIM + ": REG14 (box, xypm20, box2)", holes=[circ(50)], rho=2.35, note="Hole of radius 50 cm for the shaft (EA2ZEX3).")
slab("fluka_roof", "Hall roof, 78 cm", "concrete", CEIL, ROOF, rect(W_OUT, E_OUT, N_OUT, S_OUT), SIM + ": REG14, walls (box2, borconc, xyp620)", holes=[circ(16.5)], rho=2.35)
EW = dict(rho=2.35, serr=10, perr=130, note="FLUKA has the inner faces 2.52 m west and 4.28 m east of the beam; the 2013 floor plan reads 2.39 and 4.41 m (+-0.1). Same 6.80 m width.")
slab("fluka_wall_north", "North wall, 50 cm", "concrete", FLOOR, CEIL, rect(W_OUT, E_OUT, N_OUT, N_IN), SIM + ": REG14 (box, box2)", rho=2.35, serr=10, perr=30)
slab("fluka_wall_west", "West wall, 50 cm", "concrete", FLOOR, CEIL, rect(W_OUT, W_IN, N_IN, S_IN), SIM + ": REG14 (box, box2)", **EW)
slab("fluka_wall_east", "East wall, 50 cm", "concrete", FLOOR, CEIL, rect(E_IN, E_OUT, N_IN, S_IN), SIM + ": REG14 (box, box2)", **EW)
SN = dict(rho=2.35, note="Inner face from the floor plan (hall 6.00 m deep, wall 1.20 m). FLUKA box2 stops 15.9 cm further in, which makes the hall 5.84 m deep and closes the door opening with 15.9 cm of concrete. "
          "Not drawn: two duct slots at 21.30-21.70 m and cable holes, see FLUKA.md.")
slab("fluka_wall_south_w", "South (door) wall, 120 cm, west of the door", "concrete", FLOOR, CEIL, rect(W_OUT, DOOR_E0, S_IN, S_OUT), PLAN + "; " + SIM + ": REG14, walls", conf="drawing", serr=50, perr=50, **SN)
slab("fluka_wall_south_e", "South (door) wall, 120 cm, east of the door", "concrete", FLOOR, CEIL, rect(DOOR_E1, E_OUT, S_IN, S_OUT), PLAN + "; " + SIM + ": REG14, walls", conf="drawing", serr=50, perr=50, **SN)
slab("fluka_wall_south_lintel", "South (door) wall, above the door", "concrete", DOOR_TOP, CEIL, rect(DOOR_E0, DOOR_E1, S_IN, S_OUT), PLAN + "; " + SIM + ": hole", conf="drawing", serr=50, perr=50, **SN)
slab("fluka_door", "Sliding concrete shielding door (closed, as with beam)", "concrete", 1820, 2140, rect(197.99, 437.99, 500.60, 620.60), SIM + ": thedoor (door)", rho=2.35,
     note="2.4 x 1.2 x 3.2 m, 21.7 t; the plan says 19 t. It slides west on rails in the room next door.")

# ---------------------------------------------------------------- dump on the roof (coordinates relative to the beam axis)
def dump(id, name, mat, outer, inner, L0, Lm, L1, src, **k):
    slab(id + "_side", name + ", sides", mat, L0, Lm, rect(*outer), src, "beamline", holes=[inner], **k)
    slab(id + "_top", name + ", top", mat, Lm, L1, rect(*outer), src, "beamline", **k)
D5, D6 = (-20, 20, -20, 20), (-40, 40, -40, 40)                 # Dump5, Dump6
D1, D3 = (-82.01, 77.99, -79.40, 80.60), (-162.01, 157.99, -159.40, 160.60)   # Dump1, Dump3
dump("fluka_dump_bpe", "Dump core, borated PE", "PE_B5", D5, circ(16.5), 2468, 2491, 2506, SIM + ": E2TUBE29 (Dump5, PipBunk4)", rho=1.0)
dump("fluka_dump_ss", "Dump, inner steel", "SS", D6, rect(*D5), 2468, 2508, 2548, SIM + ": DumpSt (Dump6)", rho=8.03, note="Stainless in FLUKA since 2017; the paper has iron here.")
dump("fluka_dump_fe", "Dump, iron 1.6 m cube", "Fe", D1, rect(*D6), 2468, 2548, 2628, SIM + ": DumpIRON (Dump1)", rho=7.874)
dump("fluka_dump_conc", "Dump, concrete 3.2 x 3.2 x 2.4 m", "concrete", D3, rect(*D1), 2468, 2628, 2708, SIM + ": DUMP2 (Dump3)", rho=2.35)

# ---------------------------------------------------------------- ground and the ISR tunnel beside the shaft (cut at +-6 m, 15.0 m)
G = dict(rho=2.0, note="Moraine. Cut at the edge of the model; the ground goes on.")
ISR = lambda d, s: (-d + 0.0606 * s) / 0.9982     # planes PL1 (inner), pn1 (outer): 82.7 and 142.9 cm west of the axis, 3.5 deg off the hall axis
E1, S0, S1 = 600, -500, 700
slab("fluka_soil_top", "Ground round the hall slab", "soil", 1800, 1820, rect(-600, E1, S0, S1), SIM + ": EART (GROUND, EA2P182)", holes=[rect(W_OUT, E_OUT, N_OUT, S_OUT)], **G)
slab("fluka_soil_mid", "Ground under the hall", "soil", 1746.3, 1800, rect(-600, E1, S0, S1), SIM + ": EART (EARTH, yn1ISR)", holes=[circ(40)], **G)
slab("fluka_soil_low", "Ground round the shaft", "soil", 1500, 1746.3, [xz(ISR(82.7, S0), S0), xz(E1, S0), xz(E1, S1), xz(ISR(82.7, S1), S1)], SIM + ": EART", holes=[circ(40)], **G)
slab("fluka_isr_wall", "ISR tunnel, east wall, 60 cm", "concrete", 1500, 1746.3, [xz(ISR(142.9, S0), S0), xz(ISR(82.7, S0), S0), xz(ISR(82.7, S1), S1), xz(ISR(142.9, S1), S1)], SIM + ": ISR2a, ISR2b, ISR2c (PL1, PL5, PL6, pn1)", rho=2.35)
slab("fluka_isr_roof", "ISR tunnel, roof", "concrete", 1616.3, 1746.3, [xz(-600, S0), xz(ISR(142.9, S0), S0), xz(ISR(142.9, S1), S1), xz(-600, S1)], SIM + ": ISR2 (Y1ISR, yn1ISR)", rho=2.35, note="Cut at 6 m west of the beam.")

# ---------------------------------------------------------------- rooms south of the hall: NOT in FLUKA, scaled off the floor plan
R = dict(rho=2.35, serr=100, perr=150, note="Not in FLUKA. Scaled off the floor plan (57 px per metre); height 3.35 m read off the section on slide 11, +-0.3 m.")
def plan(id, name, r): slab(id, name, "concrete", FLOOR, FLOOR + 335, rect(*r), PLAN, conf="drawing", **R)
slab("plan_lab_floor", "Floor of the lab and entrance", "concrete", SLAB0, FLOOR, rect(W_OUT, E_OUT, S_OUT, 1583), PLAN, conf="drawing", **R)
plan("plan_lab_wall_east", "Lab and entrance, east wall", (451, E_OUT, S_OUT, 1583))
plan("plan_lab_wall_west", "Lab and entrance, west wall", (W_OUT, -279, S_OUT, 1583))
plan("plan_lab_part_w", "Wall between lab and entrance rooms, west part", (-279, -178, 1149, 1179))    # openings: changing-room door, SAS door
plan("plan_lab_part_m", "Wall between lab and entrance rooms, middle part", (-88, 242, 1149, 1179))
plan("plan_lab_part_e", "Wall between lab and entrance rooms, east part", (412, 451, 1149, 1179))
plan("plan_sas_part", "Wall between SAS and changing room", (77, 98, 1179, 1562))
plan("plan_sas_south_w", "Entrance rooms, south wall, changing room", (-279, -29, 1562, 1583))
plan("plan_sas_south_m", "Entrance rooms, south wall, middle", (61, 242, 1562, 1583))
plan("plan_sas_south_e", "Entrance rooms, south wall, east end", (412, 451, 1562, 1583))

if __name__ == "__main__":
    out = Path(__file__).with_name("fluka.json")
    out.write_text("[\n" + ",\n".join(json.dumps(p) for p in P) + "\n]\n")
    print(len(P), "parts ->", out)
