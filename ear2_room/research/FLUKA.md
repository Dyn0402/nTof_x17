# EAR2 in n_TOF's own FLUKA geometry

Written 2026-12-26. Script: `parts/build_fluka.py` → `parts/fluka.json`. Check plots: `research/plot_fluka_sections.py` →
`research/fluka_section_*.png`. L is the height above the spallation-target centre. y = (L − 19.5 m) × 1000 mm.
e and s are distances from the beam axis towards the east wall and towards the south (door) wall.

## Which file

| file on EOS (`/eos/experiment/ntof/simul/…`) | date | EAR2 hall |
|---|---|---|
| `simulation/ntof.inp` (**used**) | 27 Jul 2022 | newest FLUKA input found |
| `bkg_EAR2/ntof.inp` | 5 Apr 2022 | same hall. Adds one scoring disk at L = 19.95 m |
| `no_mod_EAR2/ntof.inp` | 11 Feb 2022 | same hall. The change is at the target (no moderator) |
| `simulation/Target3RG_Final.inp`, `simulation/mcnp/ntof.inp` | 15 Feb 2021, 8 Feb 2022 | hall, hole, door and plug cone have the same numbers |

- There is no newer or more detailed EAR2 geometry in `simul/`. The hall dates from a revision of **29 Aug 2017** (F. Ogallar), whose
  header says that the rotation angle was matched by eye to a 3D PDF and "don't trust it 100%".
- `SmallCollimator` is switched on in the file, but it only changes the **EAR1** collimator. The EAR2 bore in the file is the small
  (capture) one. The big one (96.8 → 60 mm) is only in the transport input `transport_GUI/input/ear2_Phase4_Fission.inp`.
- `drawings/`: all 15 PNGs were looked at. They show the target, its tank and the target pit. **None shows the EAR2 hall.** One is useful for the
  orientation: `tofear2_0002bot.png`. The STEP, PLT and DXF files are target drawings (`TOFLCT…`) by name. They were not opened.
- Test: 240 000 random points were compared between the JSON and the FLUKA input (own evaluator of the FLUKA bodies and regions). The
  materials agree at 99.9 % of the points near the beam axis and 98.9 % in the hall. The rest is the door wall (below), the
  duct slots and cable holes, and 4.6 mm offsets of some tubes, which I put on the beam axis.

## Heights

| level | FLUKA body | L [m] | y [mm] | Weiß 2015 | n_TOF transport input |
|---|---|---|---|---|---|
| collimator entrance | EA2P154 | 15.183 | −4317 | 15.04 | 15.083 (2017), 15.132 (2025) |
| iron → borated PE | EA2P174 | 17.183 | −2317 | 17.04 | |
| collimator exit | EA2P184 | 18.183 | −1317 | 18.04 | 18.023 (2017, measured), 18.132 (2025) |
| underside of floor slab | xypm20 | 18.000 | −1500 | | |
| ground outside | EA2P182 | 18.200 | −1300 | | |
| **floor top** | box2 | **18.400** | **−1100** | **18.16** | **18.223 (2017, measured)** |
| top of Li-PE plug | body6 | 18.463 | −1037 | floor + 0.10 | |
| lower pipe window (0.1 mm Al) | EA2P200 | 19.233 | −267 | | |
| upper pipe window (0.1 mm Al) | PipBunk9 | 20.760 | +1260 | | |
| ceiling | box2 | 23.900 | +4400 | 23.66 | |
| roof top, dump base | xyp620 | 24.680 | +5180 | 24.73 (dump) | |
| dump top | Dump3 | 27.080 | +7580 | | |

**Claim "floor top = 18.4 m, station 1.1 m above the floor":** the input says exactly 18.400 m (`RPP box2`, ymin 1840.0). With our
19.5 m the station is then 1.10 m above the floor. This is consistent only inside FLUKA:

- 18.4 m is the height of the **2011 civil-engineering plan** (revision note of 15 July 2011: "EAR2 @ 18.4 m").
- `transport/input/ear2_misalign_revised2018.inp` quotes the **alignment campaign of 2017**: floor 18.223 m, collimator exit 18.023 m.
- Weiß 2015 gives the floor at 18.16 m. The room height is 5.50 m in all sources, so the hall moves as a block.
- The exit is 0.127 m (Weiß text) or 0.20 m (2017) below the floor. With the 2025 exit (18.132 m) the floor is at 18.26–18.33 m.
- With L = 19.5 m the station is therefore 1.10 m (FLUKA), 1.17–1.24 m (2025 exit), 1.28 m (2017) or 1.34 m (Weiß) above the floor.
- Nothing in these files says that our station is at 19.5 m. **The height of the capsule above the real floor must come from photos or a
  tape.** To move everything, change `L_STATION` in the script (or shift the room and beam line in the viewer).

## Hall

| quantity | FLUKA | 2013 floor plan (INTC, slide 9) | used |
|---|---|---|---|
| inside, N–S | **5.841 m** | 6.00 m (printed) | 6.00 m |
| inside, E–W | 6.80 m | 6.80 m (printed) | 6.80 m |
| height | 5.50 m | | 5.50 m |
| beam → north / south wall | 2.194 / 3.647 m | 2.20 / 3.81 m | 2.194 / 3.806 m |
| beam → west / east wall | 2.520 / 4.280 m | 2.39 / 4.41 m (±0.1) | FLUKA |
| north, west, east walls | 0.50 m | 0.50 m | 0.50 m |
| south (door) wall | 1.359 m | 1.20 m (printed) | 1.20 m |
| floor slab / roof | 0.40 / 0.78 m | | FLUKA |
| door opening | 1.60 × 2.40 m, e = 2.42 to 4.02 m | 1.70 m wide, 0.14 m from the east wall | 1.70 × 2.40 m, e = 2.44 to 4.14 m |
| sliding door, concrete | 2.40 × 1.20 × 3.20 m, 21.7 t | 2.39 × 1.24 m, 19 t | FLUKA |

- **Door wall.** The inner face of the hall (`box2`, 374.54) and the inner end of the doorway (`hole`, 390.46) do not meet. In FLUKA 15.9 cm of
  concrete close the doorway. The plan has the inner face at the end of the doorway, so I use the plan.
- **East–west position of the beam.** FLUKA and the plan differ by 0.13 m at the same width. The aerial photo cannot decide it. The walls
  carry `pos_err_mm` = 130.
- Hall corners (inner), our frame, x north / z east, mm: (2194, −2520), (2194, 4280), (−3806, 4280), (−3806, −2520). It is a plain rectangle.
- No maze: a straight doorway closed by the block. The block is drawn closed. It slides west.
- Holes in the door wall, not drawn. Two duct slots, L = 21.30–21.70 m, with an offset inside the wall: e = −1.32 to 0 m and 1.98 to 3.28 m.
  Horizontal cable holes: Ø 22 cm at L = 20.60 m, e = −2.40, −1.95, −1.50, −1.05 m; Ø 12 cm at L = 20.40 m, e = −2.42, −1.97, −1.52, −1.07 m.
  Sloping holes: Ø 20 cm (L = 22.2 m outside) and Ø 10 cm (21.9 m), at e = −2.22, −1.72, 3.48, 3.98 m.

## Collimator, plug, pipe (radii in cm, L in m)

| part | material | L | radii |
|---|---|---|---|
| core, lower | S235JR steel | 15.183–17.183 | bore 3.45 → 1.82, out 16 |
| sleeve | S235JR steel | 15.183–16.183 / 16.183–17.183 | 16–27 / 16–30 |
| core, upper | borated PE (6 % B, 1.0 g/cm³) | 17.183–18.183 | bore 1.82 → 1.41 → 1.00, out 16 |
| sleeve | borated PE | 17.183–18.183 | 16–30 |
| vessel | Al, 5 mm | 15.183–18.183 | 27–27.5 / 30–30.5 |
| steel balls | stainless, 8.03 g/cm³ | 15.0–18.183 | out to 40 |
| exit disk | borated PE | 18.183–18.233 | 1.0–17.6 |
| **lead ring** | Pb, 4 cm | 18.193–18.233 | 17.6–38.5 |
| **floor plug** | Li-PE (7.5 % Li, 1.06 g/cm³), 23 cm | 18.233–18.463 | 6 or 9.7 to 49 |
| lower pipe | Al, 5 mm | 18.463–19.214 | 9.2–9.7 |
| lead insert in the pipe | Pb, 70 cm | 18.499–19.199 | 1.33 → 2.05 to 8 |
| lower window | Al, 0.1 mm | 19.233 | 5.6 |
| upper window | Al, 0.1 mm | 20.760 | 5.6 |
| upper pipe | Al, 5 / 6.5 mm | 20.92–22.12 / 22.125–24.91 | 9.2–9.7 / 15.85–16.5 |
| roof liner inside the pipe | borated PE | 23.90–24.81, solid to 24.86 | 7.5–15.85 |
| shaft | r = 40 cm in soil (moraine, 2.0 g/cm³), r = 50 cm at the floor slab | | |

The pipe above the floor is **n_TOF's** capture configuration, not ours. FLUKA also has a C₆D₆ ring at 19.85–19.95 m, which I left out.

**Dump** (base at L = 24.68 m): borated PE core 40 × 40 × 38 cm; stainless steel 80 × 80 × 80 cm; iron 160 × 160 × 160 cm, centre 2.0 cm west and
0.6 cm south of the beam; concrete 320 × 320 × 240 cm. The ISR tunnel wall (60 cm concrete) starts 0.83 m west of the beam, 3.5° off the hall axis,
with the tunnel roof at L = 16.16–17.46 m.

## Orientation

**Result:** the door wall is south, the beam is in the west part of the hall, and the hall axis is about 1.2° clockwise from true north (photo 1.2°, map outline 1.1°). In the
JSON the hall is parallel to x and z ("north" = hall north). `HALL_BEARING_DEG` in the script turns it.

FLUKA axes: +z is the EAR1 beam, +y is up, +x is left when looking along +z. The bunker stands in a rotated frame (`-BunkOr`, 141.84°). In FLUKA the
direction (x, z) = (0.618, −0.786) points at the door, and (−0.786, −0.618) is the hall's long direction, away from the ISR.

1. *Sign of the rotation.* The header gives the viewing axis (−sin 38.16°, cos 38.16°). It equals the direction away from the door with this sign and not
   with the other. The hall axis is also parallel to the 37.8° line of `tofear2_0002bot.png`.
2. *North.* SWISSIMAGE (swisstopo) shows building 380 with the dump box on the north block. The east edge of the roof runs 2.2° clockwise
   from grid north, which is 1.2° from true north. The OpenStreetMap outline gives 1.1°. The low entrance rooms are at the south end.
3. *East/west.* The box on the roof is centred about 3.0 m from the west edge and 5.1 m from the east edge. FLUKA has 3.0 and 4.8 m to the outer faces.
   A mirrored hall would put it in the east half.
4. *Check with the tunnel map.* With points 1–3 the EAR1 beam points to bearing 323° (north-west) and the protons on the target to 333°. OpenStreetMap
   draws the TT2/TT10 tunnel, which brings the protons, at 333–343° within 400 m of the hall. This assumes that the last part of the proton line is
   parallel to TT2. The line on the map has no direction, so this check fixes the angle but not a 180° turn. Points 1–3 fix the turn.

**Conflict with `WEB.md` and with an older FLUKA picture.** `WEB.md` infers from Vlachoudis 2018, slide 74, that the EAR1 line leaves on the side of the
1.2 m wall (south). That picture shows the thick wall towards +z. The 2022 input has it on the other side. The picture probably shows the hall
before the 2017 rotation (an inference). In that picture the EAR1 beam is parallel to the hall axis. The proton line would then be about 35° away from
the TT2 tunnel on the map. The 2022 input agrees with the map. The hall itself is the same in both cases: only the EAR1 direction changes.

**What remains open.** The angle of 38.16° itself was matched by eye, so the EAR1 bearing is good to a few degrees. The hall against north does not
depend on it. We have no measurement here of how exactly our arms were parallel to the walls.

## Where FLUKA and other sources disagree

| item | FLUKA | other |
|---|---|---|
| floor level | 18.40 m | 18.16 m (Weiß), 18.223 m (2017 survey) |
| Li-PE at the floor | 23 cm thick, top 6 cm above the floor | "0.1 m thick plates" (Weiß), about 20 cm (Tanaka 2025) |
| lead above the exit | one 70 cm insert | 12 cm + 45 cm with a valve between (Weiß) |
| collimator bore | smooth cone to Ø 20.0 mm | steps, Ø 70 → 21.8 mm (Weiß, table 2) |
| last 40 cm of the core | borated PE (regions named B4C) | B₄C cylinders (Weiß) |
| collimator vessel | Ø 55 / 61 cm | Ø 68 cm (Weiß) |
| steel balls | solid density (about 1.7 × too heavy for packed spheres) | 4 t, with a 1.5 m concrete ring below the vessel (Weiß) |
| dump | 80 cm stainless core | iron (Weiß) |
| top of the last pipe | 5 cm vacuum gap | 5 cm lead disk (Weiß) |

## Not in FLUKA

- Our set-up, the pipe as we had it, any lead or PE stacked on the floor, frames, racks, crane, cable trays, ducts, detector support pillars.
- Wall lining, outer cladding, wall paint, stairs, lab, airlock, changing room, the technical floor above the lab.
- I added the walls of the lab and entrance rooms from the 2013 floor plan (ids `plan_*`, "drawing", ±10–15 cm; height 3.35 ± 0.3 m). Their roof is
  missing.
- The ground is cut at ±6 m and at L = 15.0 m.

## Sources
- Weiß et al., NIM A 799 (2015) 90: https://uhra.herts.ac.uk/id/eprint/4987/1/EAR2BeamLine.pdf
- E. Chiaveri, INTC October 2013, slides 9–11: https://indico.cern.ch/event/276082/contributions/625038/attachments/500798/691731/INTCOctober2013_f.pdf
- V. Vlachoudis, n_TOF Winter School 2018, slide 74 (see `WEB.md`)
- SWISSIMAGE: https://wms.geo.admin.ch ; map: OpenStreetMap way 29245487 (building 380), way 317804190 (TT2/TT10)
