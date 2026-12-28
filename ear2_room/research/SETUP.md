# Our set-up as parts: sources, conflicts, masses, dates

`parts/build_setup.py` writes the 405 parts of `parts/setup.json`. `parts/check_setup.py` looks for overlaps, prints the
mass tables below and draws `research/setup_check.png`. The frame is that of `SCHEMA.md`.

An arm has three axes. W points outward from the beam, V points up, and U is tangential. (U, V, W) is right-handed.

| arm | W | U | window face W (mm) | pinwheel shift along −U (mm) |
|---|---|---|---|---|
| A | +z | +x | 204.5 | 16.35 |
| B | −x | +z | 204.0 | 15.75 |
| C | −z | −x | 204.5 | 17.3 |
| D | +x | −z | 204.0 | 15.5 |

## 1. The module mesh `mx17_module.bin`

File: `/home/dylan/PycharmProjects/lnl_x17/site/assets/mx17_module.bin` (509,772 bytes, 41,686 triangles). Its index is
`/home/dylan/PycharmProjects/lnl_x17/planning/out/mx17_mesh.json`. There is one module, from the CAD v1.3.

- The file holds 10 buckets, one per material look. The index gives for each bucket `nv`, `ni`, `voff` and `ioff`.
- The vertices are `nv` triples of little-endian int16 at byte `voff`. Multiply by 0.02 to get (dr, t, z) in mm.
- The indices are `ni` little-endian uint16 at byte `ioff`, three per triangle.
- dr is the depth behind the window face, t is tangential (= U before the pinwheel shift), z is up.

| arm | world x | world y | world z |
|---|---|---|---|
| A | t − 16.35 | z | 204.5 + dr |
| B | −(204.0 + dr) | z | t − 15.75 |
| C | −(t − 17.3) | z | −(204.5 + dr) |
| D | 204.0 + dr | z | −(t − 15.5) |

These four maps are rotations with a shift, without a mirror. The triangles of nine buckets are wound inward in our
frame (checked with the signed volume), and those of the bucket `m1`/`dark` outward. Therefore swap two indices per
triangle in the nine buckets, or draw both sides. When the mesh is shown, hide the parts whose id starts with `mx17_`.

The mesh draws the readout board 1.70 mm thick. The real board has 0.53 mm, and `setup.json` uses that.

## 2. Sources

| part | source | confidence |
|---|---|---|
| window faces, pinwheel | whiteboard of 30 June, `PXL_20260630_100936126.MP.jpg` | measured |
| depth of plastics and liquids | notebook of 17 July, `PXL_20260717_164630425.jpg` | measured |
| U and V of the liquids | notebook of 17 July, `PXL_20260717_164624282.jpg` | measured |
| module | CAD v1.3, detector ledger of 17 December | drawing |
| wall front frames, bars and SiPM boards | CAD of October 2025 (`lnl_x17/mechanics/ntof_mechanics.json`) | drawing |
| wall rear sheets (2 mm Al) | removed before July, so dropped in `edits.json` (`docs/SIPM_WALL_ALUMINIUM.md`) | Riccardo Mucciola, 28 December 2026 |
| plastic paddle | `paletta_e_supportoPM.pdf` and `.stp` | drawing |
| liquid cell | `LS X17.step`, through `SimConfig.hh` | drawing for the shape |
| clamps | `assembly of scintillators.stp`: 60 × 61.5 × 50 mm, 83.5 cm³ | drawing for the size, photo for the place |
| frame | four photos fitted together, scale from the chamber CAD, 5 px rms | photo |
| holders | photo `0717_090359234`, scale from the liquid cell, 3 px rms; lengths from offer OC26-0450 | photo (A, B), guess (C, D) |
| capsule | shape from `SimConfig.hh`, position from the n_TOF tracks | measured |

The profile mass of 0.9 kg/m (30 × 30 mm, slot 8, Bosch 3842990720) comes from dealer pages, for example
<https://esd.equipment/en/bosch-rexroth-3842990720-1000.html> and <https://eltra-trade.com/products/bosch-rexroth-3842990720>.
We read them through a search result. One RS listing says 2.7 kg/m for the 3 m piece, which is probably the mass of the whole piece.

The local checkout of `MX17_Full_Geant` is 18 commits behind `origin/main`. We read `origin/main` (f391c10) and did not
change the checkout.

## 3. The notebook against Geant4

All the numbers that `SimConfig.hh` uses agree with the pages. Values in cm.

| quantity | A | B | C | D | in SimConfig |
|---|---|---|---|---|---|
| wall container depth (b) | 3.5 | blank | 3.5 | 3.5 | 3.5 on all arms |
| wall back to plastics (c) | 6.3 | 6.1 | 6.1 | 6.5 | same |
| wall back to the front edge of the carbon (f) | 12.3 | 12.7 | 12.7 | 12.3 | same |
| left reference to slab (a) | 8.1 | 6.1 | 5.7 | 8.3 | same |
| right reference to slab (b) | 7.5 | 8.8 | 9.3 | 6.9 | cross-check only |
| slab above the bar (d) | 1.7 | 1.7 | 1.6 | 1.6 | same |
| corner step on the whiteboard | 3.27 | 3.15 | 3.46 | 3.1 | half of it |

Points where the reading is ambiguous:

- The last digit of A c and D a looks like a 3 or a 7. We read 6.3 and 8.3. With 8.7, a + slab + b would exceed the
  60 cm reference by 7 mm instead of 3 mm on arm D. For A c nothing on the page decides.
- On arm A, a + slab + b gives 60.7 cm. The left value puts the cell at U = +6.3 mm, and the right value at −0.6 mm. We keep the
  left value, as Geant4 does. The uncertainty on U is therefore about 7 mm on A and 3 mm on D.
- The gap c of the "Liquid centering" page is 0.0 cm on A and "+1.5 cm ?" on D. It goes from the neck side of the
  cell to the right reference. The STEP file puts the end of the funnel 21 mm (A) and 24 mm (D) beyond that reference. We do not know which edge was
  meant, and we did not use this number.
- The height of the bar above the bottom of the wall is written as "d = 6.8 cm" next to a correction. In the sketch the letter is g.
  With 6.8 cm the four cells are centred within 0.7 mm, which supports the reading.
- The whiteboard also shows 9.7 cm from a chamber to the frame. Taken from the window face, it gives 301.5 mm for
  the inner side of the frame. The photos give 302.4 mm. We therefore read it that way.

## 4. Conflicts

1. **Frame posts.** The CAD of October 2025 has posts of 55 × 55 mm, 783 mm long, 18.6 kg in all. The photos show profiles of
   30.0 ± 0.6 mm at 302 to 332 mm from the beam, from y = −836 to +386 mm. We use the photos (4.4 kg in all).
2. **Wall depth.** The CAD wall is 29.5 mm deep and the notebook gives 35 mm. The plates are at the CAD depth. The
   bars are at the depth of Geant4, which is about 5 mm further out than in the CAD.
3. **Plastic thickness.** It is 20 mm in Geant4, 24 mm on the drawing, and 25 mm in the survey with the wrapping. We use 20 mm.
4. **Liquid volume.** The run report gives 6.5 L per cell and the handling procedure 4 L. We use 6.5 L with a mean thickness of 29.3 mm.
   The true profile is about 41 mm in the middle and 16 mm at the edge.
5. **Pipe flange under the set-up (for the beam-line part).** We triangulated the top flange from two photos (`0701_094514086`,
   `0702_WA0003`). It is at y = −540 ± 40 mm with a diameter of about 270 mm, on the axis within 15 mm. `parts/fluka.json` has the pipe going up to
   y = −267 mm. In the photos nothing stands between the flange and the chambers.
6. **B₄C target.** The photo `0714_180726382` shows the disc on that flange. The B₄C analysis assumed the height of the capsule,
   which is about 50 cm higher.
7. **Date of the capsule.** The B₄C README puts the capsule in the beam from 15 July, about noon. The run report says that it went in on 14 July. The photo
   of 14 July, 20:07 local time, shows the B₄C disc and no capsule. We use 15 July.

## 5. Masses (kg)

| material | A | B | C | D | common | total |
|---|---|---|---|---|---|---|
| aluminium | 14.3 | 14.3 | 14.3 | 14.3 | 20.3 | 77.4 |
| liquid scintillator | 5.6 | 5.6 | 5.6 | 5.6 | | 22.3 |
| plastic scintillator | 3.2 | 3.2 | 3.2 | 3.2 | | 13.0 |
| carbon fibre | 1.9 | 1.9 | 1.9 | 1.9 | 0.007 | 7.7 |
| other plastic | 1.7 | 1.7 | 1.7 | 1.7 | | 6.8 |
| circuit boards | 0.6 | 0.6 | 0.6 | 0.6 | | 2.4 |
| printed plastic | 0.4 | 0.4 | 0.4 | 0.4 | | 1.8 |
| steel | 0.03 | 0.03 | 0.03 | 0.03 | 0.6 | 0.7 |
| glass (PMT, guess) | 0.1 | 0.1 | 0.1 | 0.1 | | 0.4 |
| **total** | **28.0** | **28.0** | **28.0** | **28.0** | **21** | **133** |

The arms are equal because the same objects are assumed on all four. Per arm: liquid cell 8.2, wall 5.7, module 4.5, plastics 3.8,
holder 3.4, frame bars 1.6, INFN plates and boards 0.8. Of the common 21 kg, 13.1 kg are the four long base profiles, whose lengths and mass per metre are guesses.

## 6. Dates

| date (local) | what | source |
|---|---|---|
| 30 June | four chambers in the frame | whiteboard; photos of 1 July |
| 1 July | SiPM wall on B only | photos |
| 9 July | the other three walls and the eight plastics | run report, photos |
| 13–14 July | liquids, two per day; the arms of each day are not recorded, so all are dated 14 July | run report |
| 14 July, evening | plastics moved in front of the liquids | run report; photo `0714_142714149` shows them behind |
| 10 July 17:45 – 14 July 15:00 | "Marex" target on strings | B₄C README |
| 14 July 20:00 – 15 July ~12:00 | B₄C disc, 2.5 mm | B₄C README, photos |
| 15 July – 10 August | ³He capsule | run report, B₄C README |

The holder of the plastics and liquids is dated 9 July. The 9 July photos show it under construction.

## 7. What is missing

- Cables, ribbon cables, gas tubes, connectors and screws are not included. The blue ribbon cables under the chambers are a visible amount.
- PMTs and bases of the plastics, the steel rods of the liquid PMTs, and the liquid in the expansion bottles are not included. Their masses are not known.
- The size and material of the "Marex" target are not recorded, so it is not in the parts.
- The arrangement of plastics and liquids before the evening of 14 July was not measured.
- Four of the eight 800 mm profiles in the offer, one of the four 600 mm profiles per arm, and part of the 200 mm pieces were not found in the photos.
- The holders and clamps of C and D are copied from A and B.
- The height of the steel body in the gas line of the capsule is known to about 70 mm only.
- The north–south base profiles are poorly placed, above all the west one. If the room photos give the same profiles, drop `frame_long_E` and `frame_long_W`.

## 8. Checks

- No part of one arm overlaps a part of another arm.
- Between different objects, brackets touch the support plates over less than 1 mm, and the side clamps of B and C enter their profile by 2 mm. The clamps overlap the cells because they are drawn as full blocks.
- The view of arm A in `setup_check.png` agrees with photo `0717_090359234`: PMT to the right (+x), bottle above it, clamps below and at the left.
- The capsule position from the tracks, projected into photo `0722_081100684`, falls 15 px from the capsule, about 5 mm. The scale of that photo comes from the chambers.
