# The field cage ("degrader") of the MX17 chambers

Recorded 2026-12-16. This note collects what we know about the field cage, which we also call the degrader boards. It
answers most of question `q_fieldcage` of the spec page (`spec.py`) and item 9 of `CONSTRUCTION_DOSSIER.md`.

Sources:

- **[CAD]** the module CAD, `MX17 2026 v1.3 05 06 2026.stp` (Solid Edge, Timoté Dannely-Lamborion, 5 June 2026). Stephan
  sent it again on 16 Dec 2026, and it is the same file we already had (md5 `18f1987e…`). Copies:
  `$WORK_DATA/lnl_x17/cad/mx17_module/` and EOS (`lnl_x17/mechanics/CAD_INVENTORY.md`).
- **[D]** Dylan's description of how the field cage is assembled (30 Nov and 16 Dec 2026).
- **[HV]** the CAEN monitor of the June cosmic bench (vmon and imon of each chamber's drift channel).

Scripts, in `field_cage/`:

| script | what it does | output |
|---|---|---|
| `field_cage_cad.py` | reads the four boards from the STEP file and lists their copper bands and holes (needs OCP: `~/.venvs/cq/bin/python -I`) | `out/field_cage_cad.json` |
| `field_cage_currents.py` | the chain resistance of each chamber from the measured drift voltage and current | `out/field_cage_currents.json` |
| `make_figure.py` | the figure below | `out/field_cage.png`, `out/field_cage.csv` |

![The field cage](field_cage/out/field_cage.png)

*Figure. (a) A cut through the side wall of the drift volume, as built. The copper rings (orange) are on the gas side of
the 1.6 mm board. The top ring touches the cathode through a pogo pin. The resistors are soldered between the rings,
and a wire takes the bottom of the chain to ground. (b) The potential of each ring, as a fraction of HV_drift,
against the potential that a uniform drift field has at the same height (black line). Blue: the chain of three equal
resistors of chambers A, C and D. Orange, dashed: a chain of two, which is what chamber E's current indicates, drawn
for the case where the bottom ring goes straight to ground. The grey bands are bare FR4.*

## 1. What the field cage is for

The drift volume is 30 mm tall and about 407 mm wide. Inside it, the cathode and the mesh make a uniform drift field.
At the sides of the volume, however, nothing fixes the potential, so the field bends there. A field cage fixes the
potential of the side walls so that it follows the potential of the interior. For this purpose, each wall carries
copper rings held at intermediate potentials by a resistor chain.

## 2. The geometry, from the CAD

The CAD contains four identical boards, one on each side of the 410 mm aperture of the aluminium gas frame [CAD]. Each
board is 408.4 mm long and 31.6 mm tall. It is 1.6 mm of FR4 with 17 µm of copper on the gas side, so 1.617 mm in
total. The CAD draws the copper as bands that stand 17 µm proud of the board face. The outer face of the board, against
the frame, has no copper.

The bands run the full length of the board. The table lists them by height above the bottom of the gas frame. That
height is the mesh plane to within 0.1 mm, because the CAD puts the top of the readout board 0.1 mm above it.

| height above the mesh plane | band |
|---|---|
| 0 – 5 mm | bare FR4 |
| 5 – 10 mm | copper, ring 1 (bottom) |
| 10 – 15 mm | bare FR4 |
| 15 – 20 mm | copper, ring 2 (middle) |
| 20 – 25 mm | bare FR4 |
| 25 – 30 mm | copper, ring 3 (top). It ends at the cathode plane (30.0 mm). |
| 30 – 31.6 mm | bare FR4, above the cathode |

So the field cage has three rings. Each ring is 5 mm wide, the rings are on a 10 mm pitch, and 5 mm of bare FR4
separates them. The band next to the mesh is bare FR4, not copper.

Each board also has holes through it [CAD]:

- six holes of 1.6 mm on a 76 mm pitch, at 12.5 mm height (in the bare band between rings 1 and 2), probably for
  mounting;
- one hole of 2.2 mm at 7.5 mm height, in the middle of ring 1;
- one hole of 2.0 mm at 22.5 mm height, in the bare band between rings 2 and 3.

The CAD does not show the resistors, the wires or the corner connections.

## 3. How it is assembled

From Dylan [D]:

- At each corner, the bands of neighbouring boards are joined by a small soldered connection. Each band therefore
  becomes one ring all the way around the drift volume (30 Nov).
- **The top ring is connected to the cathode by a pogo pin.** The pogo pin is soldered to the top ring. The drift
  cathode slots in from above, and the pogo pin presses on its copper (16 Dec). So the top ring is at HV_drift.
- **The resistors are soldered directly between the rings:** one from ring 3 to ring 2, and one from ring 2 to ring 1
  (16 Dec).
- **A wire is soldered to the bottom ring and goes out to ground.** Dylan was not sure whether a resistor sits between
  the bottom ring and that wire (16 Dec). Section 4 answers this from the currents. On 30 November Dylan had already
  described this layout: "Top is drift voltage, then 3 ~1 GOhm (like 10% variation I think) resistors: 2 between each of
  the other two bands and 1 between last band and ground. Can verify this with the current draw." The currents of
  section 4 agree with his description.

## 4. The resistor chain, from the cathode current

The cathode draws no current except through the field-cage chain. Therefore the drift voltage divided by the drift
current is the resistance of the chain. We use the measured voltage (vmon), not the voltage in the sub-run name
[HV].

| chamber | measured drift voltage | drift current | chain resistance | sub-runs |
|---|---|---|---|---|
| A (det3) | 100 – 1100 V | 0.030 – 0.370 µA | 2.98 GΩ (2.94 GΩ from the slope of the drift scan) | 72 |
| B (det2) | 1000 V | 0.002 – 0.009 µA | > 100 GΩ: no chain | 30 |
| C (det6) | 699.5 V | 0.254 – 0.290 µA | 2.74 GΩ at the lowest resist voltage (400 V) | 30 |
| D (det7) | 700 V | 0.227 – 0.238 µA | 3.02 GΩ | 30 |
| E (det4) | 599.5 V | 0.307 µA | **1.95 GΩ** | 18 |

For chamber A, the current is proportional to the voltage across the whole drift scan of 27 June (100 to 1100 V). The
intercept is −0.005 µA, which is zero within the 1 nA steps of the monitor. So the chain is ohmic and nothing else
draws current from the cathode.

Chamber C's drift current rises from 0.254 to 0.290 µA as its resist voltage goes from 400 to 530 V. Some small
extra current from the resist side therefore reaches C's drift channel. For this reason we quote C at the lowest
resist voltage. Chamber D shows the same rise, but it is about three times smaller (0.227 to 0.238 µA).

**Chamber E has two thirds of the resistance of the others.** E's chain is 1.953 GΩ, and A's is 2.975 GΩ. The ratio
is 0.656, which is 2/3 to within 2 %. The simplest reading is that all the resistors are of one value, about 1 GΩ,
that A, C and D carry three of them, and that E carries two. Per resistor this gives 0.99 (A), 0.91 (C), 1.01 (D) and
0.98 GΩ (E). The spread of about 10 % between chambers is the spread of the resistors themselves.

**This answers the open question of section 3.** Only two resistors fit between the three rings. A chain of three
resistors therefore needs **a third resistor between the bottom ring and the ground wire** on chambers A, C and D.
Chamber E is missing one of the three. The current cannot say which one. The bottom ring may be wired straight to
ground, or one of the resistors may be bridged.

The currents measure only the total resistance. We do not have the value of a single resistor. If the resistors were
1.5 GΩ, A, C and D would carry two each, but then E's 1.95 GΩ would not be a whole number of resistors. We therefore
consider three resistors on A, C and D, of about 1 GΩ each, the reading the data support. This is also Dylan's own
description of 30 November (three resistors of about 1 GΩ, about 10 % spread). The value printed on a resistor is not
known.

**Chamber B has no chain.** Its drift channel draws 2 to 9 nA at 1000 V on every night from 17 June. Before
16 Dec 2026, some notes and the technical report said that B drew 0.336 µA on 17 June. That was a naming mix-up. On
17 June the run configuration called the Arnaud board (B) `mx17_1` and the Stephan 15 June board (A) `mx17_2`. The
0.336 µA belongs to A, which draws the same current on every other night. Without the chain, B's rings float. We do
not know whether B's chain was never fitted or was removed.

At n_TOF, a different HV supply read 0.180 µA at 700 V on A, C and D alike (3.9 GΩ). That is 30 % more resistance
than the bench measured for the same chambers. Since the three chambers read the same value to the last digit, we
think it is that supply's current monitor, not the chains. We do not use it.

## 5. What this means for the drift field

A uniform drift field puts a potential of HV_drift × h / 30 mm at a height h above the mesh. With three equal
resistors, the rings sit at 1/3, 2/3 and 1 of HV_drift. Each of those is the potential of the interior at the *upper*
edge of the ring: 10, 20 and 30 mm. Therefore, at the centre of each ring, the ring is 1/12 of HV_drift closer to the
cathode potential than the interior next to it. This is about 58 V at 700 V, or the potential of a plane 2.5 mm higher
up. The offset is the same on all three rings (panel b of the figure).

An electron near a wall that is closer to the cathode potential than the interior is pushed away from the wall.
Therefore this offset pushes the drift lines inwards, away from the walls. That is the same sign as the X-angle bias
near the unpassivated sides: charge released near the cathode lands further inside than it started (technical report,
§ "The fringe field at the unpassivated sides, and the field cage").

The bare FR4 between the rings, and the 5 mm of bare FR4 next to the mesh, have no defined potential. Their potential
is set by whatever charge collects on the FR4 surface. The part of the wall potential that alternates with the 10 mm period of the rings decays over
10 mm / 2π ≈ 1.6 mm, so it matters only right at the wall. However, the average offset of the wall decays into the drift volume over about g/π ≈ 9 mm, as at an
open edge. So the field cage reduces the fringe field, but it does not remove it within about 10 mm of the wall.

Chamber E, if its bottom ring is wired straight to ground, has ring 1 at 0 and ring 2 at HV_drift/2. In that case
ring 1 is 1/4 of HV_drift below the interior and ring 2 is 1/12 below. Near the mesh, E's walls would then pull the
drift lines outwards instead of pushing them inwards. We have not checked this against E's edge data.

Before 16 Dec 2026, the technical report assumed that the bottom ring sits right next to the mesh, which gave a
mismatch of 1/3 of HV_drift. The CAD shows that this is not the case. The mismatch is 1/12 of HV_drift, four times
smaller.

## 6. What we do not know

- The value printed on the resistors. The count of three on A, C and D rests on the currents and on E's ratio (§4).
- Which link of E's chain is missing. None of the three possibilities reproduces E's small edge bias (next point).
- Whether B's chain was never fitted or was removed.
- The potential of the bare FR4 bands. It depends on surface charge, which we have no measurement of.
- The size of the edge bias. `field_cage/edge_potential.py` solves the wall in two dimensions (16 Dec 2026, output in `out/edge_potential.txt`). With three resistors and
  no charge on the FR4, the electrons are pushed outwards (tan bias −0.10 at 5–10 mm), because the grounded frame pulls the bare FR4 down. If the FR4 has charged up until no field line
  ends on it, they are pushed inwards (+0.07). Chambers A and C show +0.13 and +0.11. The sign therefore requires charged FR4, and the model gives about half of the size.
  For chamber B (no chain) the model gives −0.38 on both sides, while the data have −0.17 and +0.31, so B has an asymmetric cause that the model does not contain.
- The field near the walls in three dimensions. No field map of the chamber edge exists: the Garfield/gmsh field map
  (`MX17_Geant/response/meshcell/solve_fieldmap.py`) is a single periodic mesh cell with Neumann side walls, and
  Geant4 builds the four boards as plain FR4 for their material only. The ring geometry above is what a field map of
  the edge would need.

## 7. Where this is used

- `spec.py` (the detector spec page): the field-cage element and `q_fieldcage`.
- `CONSTRUCTION_DOSSIER.md`: the field-cage row and item 9.
- `papers/paper1_techreport`: § T2 (design) and § T7 (the fringe field and the field cage).
- `MX17_Geant/design/GEOMETRY_FROM_CAD.md`: the field-cage row of the as-built stack.
