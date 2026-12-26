# The EAR2 room from the campaign photos

Made on 2026-12-26 from our own photos. The parts are in `parts/photo_room.json` (81 parts, written by `parts/build_photo_room.py`),
the camera poses in `parts/poses_room.json` (17 photos). `research/photo_room_check.png` shows the plan and the parts drawn on four photos.
The frame is that of `SCHEMA.md`. Photo names carry UTC. Local time is UTC + 2 h.

## 1. Main results

| quantity | this work | other sources |
|---|---|---|
| **Height of the chamber centre above the floor** | **1.55 m, ±0.02 (fit), ±0.05 in all** (floor at y = −1546 mm) | −1340 (Weiss15), −1277 (2017 survey), −1100 (FLUKA), all for L = 19.5 m |
| Beam axis to the west wall | 2.41 ± 0.02 m | plan 2.39, FLUKA 2.52 |
| Beam axis to the north wall | 2.17 ± 0.04 m | plan 2.20, FLUKA 2.19 |
| Beam axis to the south wall | 3.86 ± 0.03 m | plan 3.81, FLUKA 3.65 |
| Beam axis to the east wall | 3.9 ± 0.4 m (one photo, weak) | plan 4.41, FLUKA 4.28 |
| Lower end of the upper pipe | y = +1105 ± 15 mm, flange Ø 285 mm | FLUKA window at y = +1260 |
| Columns | **three**, not four: SE, NE and W | the 2013 plan also shows three |

- **The photos contradict all three floor values, if the chamber centre is at L = 19.5 m.** The photos measure only the distance
  from the chambers to the floor. Therefore either the floor is lower than in these sources or the station is higher than 19.5 m.
  With the floor at 18.16, 18.223 or 18.40 m, the station would be at L = 19.71, 19.77 or 19.95 m. The photos cannot choose.
  This matters for the time of flight as well as for the model.
- For the model, put the floor at y = −1546 mm. The whole FLUKA hall has to be shifted for this, or the parts on the floor will sit 0.45 m below it.
- The walls agree with the 2013 plan. The FLUKA south and west walls are off by 0.21 and 0.11 m.

## 2. How the scale and the orientation were fixed

1. **Structure from motion.** pycolmap connected 57 photos in one model, with a mean residual of 0.93 px on 1800 px wide pictures.
2. **Joint fit.** We then fitted together 13,379 observations of 3,589 automatic points and 208 hand clicks on 85 points in 11 photos. The focal lengths are
   tied to EXIF within 1.5 %, and there is one distortion per lens. The fit holds 42 cameras. The median residual is 0.7 px for the automatic points and 3 px for the clicked ones.
3. **Scale and origin.** Chamber A fixes both: the aperture of its back plate is 402 × 402 mm, and it lies at z = 254.2 mm, centred at x = −16.35 mm.
4. **Compass.** The walls carry signs "north", "west" and "south". The door is at the east end of the south wall, as on the plan.
5. **Walls in the fit.** The plan distances enter with an error of 100 mm each. An earlier fit with hand-clicked points only and free walls gave W 2.40 ± 0.06, N 2.19 ± 0.09 and
   S 3.90 ± 0.08 m, so the agreement with the plan is not put in by hand.

Checks that did not enter the fit:

- The flanges of the upper pipe come out at 280–288 mm and 426–428 mm. The standard ISO-F flanges are 285 mm (DN200) and 425 mm (DN320).
- The pipe has an outer diameter of 194–204 mm. FLUKA has 194 mm. The axis of the pipe lies within 10 mm of the beam axis.
- The detector agent fitted the frame posts from other clicks: 317 mm from the axis, y from −836 to +386. We find 318 mm, −827 to +381.
- The door handle is 1.06 m above the bottom of the door, and the table top is 0.71 m above the floor. Both are usual heights.

### The floor in more detail

- The floor is seen in 6 photos of the fit, through tape crossings, column feet and the bottom of the south wall.
- With hand-clicked points only, forcing the floor to −1340 raises χ² by about 38 for one parameter. With −1277 it is about 59.
- Leaving out one photo at a time moves the floor between −1599 ± 50 and −1513 ± 32. A scale change of 1 % moves it by about 15 mm.
- Nine automatic points lie below y = −1510, and none of them was clicked. A floor at −1340 or higher would put them in the concrete.
- **One tension.** The ceiling plate comes out at y ≈ +4360, 5.9 m above the floor, against 5.50 m in the literature. The upward view has a weak lever arm there, with an error of about 150 mm.
  When we force 5.49 m, the floor moves to −1512 ± 28. The total error of 50 mm covers this.

### Photos whose pose must not be used

The four arms look alike, so the program placed some side views on the wrong arm. This concerns all `0717_0900*` and `0810_0719*` photos, and some of `0714_1427*`.
We found this by drawing the columns on them, and we left them out of the final fit. For the lifting gear and the tray of arm D we used such views after a turn by 90° about the beam.

## 3. Items

Errors are for the position. "Assumed" sizes are marked in the `note` of each part.

| item | size (mm) | where (mm) | error | photos | confidence |
|---|---|---|---|---|---|
| Column SE | plate 207 wide, total depth 191, top y = 2430 | plate face x = −807, z 570–777 | 15 | `0707_073318604`, `0701_094517324` | good |
| Column NE | same | mirror image, x = +807 | 40 | `0707_073314942`, `0810_073843910` | good (overlay), own fit weak |
| Column W | 213 wide, depth not seen | plate face z = −1012, x −104 to 109 | 25 | `0810_072331838` | good |
| Column feet | 530 × 475, levelling bolts | under the columns | 40 | `0810_073843910` | SE measured, others by symmetry |
| Top frame | N–S profile 1780 long, 200 high; two E–W profiles about 90 | y about 2050; E–W at x = −830 and +850 | 50–70 | `0810_0723*` | good |
| Lifting gear at column W | rusty block 120 × 116, tube Ø 42, profile "970" | x ≈ 0, z ≈ −920, block at y = 50 | 50 | `0810_071932041`, `0717_090034150` | medium |
| Upper pipe | Ø 197, from the large flange up Ø 330 | flanges at y = 1105, 1430, 1527, 1637, 1747, 2005, 2320 | 15 | `0810_0723*` | very good |
| Ceiling plate | octagon, 1020–1100 across | ceiling | 150 | `0810_072329293` | medium |
| Pump port and hose | from the last section to the north | y = 1254 | 30 | same | good |
| Crane beam, blue | about 270 high | x ≈ 1850, y 3455–3725 | 150 | `0810_073848370` | medium |
| Duct | Ø about 410 | y ≈ 2550, z ≈ −1950, north end x = 1860 | 150 | `0810_0723*` | medium |
| Cable trays | three levels | y = 1102, 1305, 1465, west and north walls | 100 | same | good in height |
| Gas panel | 694 × 460 | x 219–913, y −344 to 115, west wall | 50 | `0810_072340927` | good |
| Blue patch frame | 528 × 1640 | x = 1810, z −1308 to −780 | 60 | `0701_094514086` | good |
| DREAM rack | 451 × 658 | x −1146 to −695, z −492 to 166, top y = −483 | 40 | `0707_073318604` | good |
| Stand, black pillars | 480 × 400, 1405 high | from 14 July at (−945, −632) | 100 | `0714_142714149` | medium |
| Spill trays | about 560 × 335 | 365 to 700 from the beam, top y = −620 | 60–100 | `0810_073843910` | **Corrected 27 Dec:** 600 × 400 × 155 mm, three trays (A, C, D), none under B: `review_2026-12-26/bins.md` |
| White pump, pump cart | assumed | (1770, −690) and (930, −2050) | 100 | `0810_072340927` | medium |
| Cylinder under yellow mats | Ø about 400, length unknown | x ≈ 1850, z from 2300 east | 200 | `0810_073843910` | position only |
| White drums, sector plate | guessed | NE corner; east wall | 400–500 | `0810_091300525` | guess |
| Tables, ring frame | see parts | south wall; SW corner | 150–400 | `PXL_20260629_153439078` | medium |

- The "grooved-profile column" of `0810_0738*` is column SE seen from behind.
- The plates of SE and NE face each other (north and south). The sides of our set-up are parallel to them, so the columns are not turned by 45°.
- The holes of the plates carry level marks from other experiments.
- Not modelled: ladders, hoses, loose cables, brackets, the pendant control, small wall boxes and the wire mesh.
- **Overlap with `setup.json`.** `frame_long_E` and `frame_long_W` are the support beams, so they are not repeated here. In the photos the east beam (front edge at z = 649 ± 7) lies on
  brackets on the plates of SE and NE. Its centre is therefore x = 0 and not −150, and the hand-written mark on it reads "1550".
- **Overlap with `fluka.json`.** Hide `fluka_window_up`, `fluka_pipe_up*` and the part of `fluka_pipe_wide` below the ceiling when the `photo_pipe_up*` parts are shown.

## 4. What changed

| date | state |
|---|---|
| 29 June, 17:34 | No chambers. Vacuum chamber, pile and rack in place. **The support frame was about 0.4 m higher than later** (y ≈ −445, against −838), if its east beam was at the same z. Stand with black pillars in the SW corner. |
| 1–2 July | Support frame at y ≈ −838, ring frame and chambers in it. No spill trays. |
| 7 July | Same room. Rack, stand and pumps not moved. |
| 7–10 July | Leak detector cart and Al box under the gas panel. Still no spill trays in the photos of 10 July. |
| 14 July | Spill trays under the arms. The stand is now next to the rack, close to arms B and C, with the NIM/HV crates. Scope and supplies on the rack. |
| 17 July | Three spill trays (A, C, D; corrected 27 Dec, B had none). Small step ladder on the north side. |
| 22–23 July | Stand unchanged. Perforated sector plates at the east wall. We do not know since when. |
| 4 August | The photos show the pile only. No change of the room can be read from them. |
| 10 August, 09:20–09:40 | Same as July. Large Al ladder at arm A. Target gas panel hangs next to the upper pipe and is being taken down. |
| 10 August, 11:13 | Spill trays, crates and gas panel stand at the east wall. |
| 10 August, after 15:45 | The rack has left its place and the arms are dismantled. |

The dates of the trays and of the stand are the first photo in which they appear. The move of the stand happened between 7 and 14 July.

## 5. Ranking for the background

The first column is a mass from our sizes and assumed densities, so it is good to a factor of 2 at best. The second is the mass divided by 4πr² from the capsule, which
is a rough measure of what a thin object scatters. The pile, the set-up, the lower pipe and the walls are not included.

| rank | item | mass (kg) | mass / 4πr² (kg/m²) |
|---|---|---|---|
| 1 | three Al columns, together | 580 | 21.3 |
| 2 | cable trays with cables, north and west | 650 | 6.4 |
| 3 | DREAM rack and instruments on it | 120 | 5.9 |
| 4 | stand with NIM/HV crates, from 14 July | 113 | 5.5 |
| 5 | spill trays (PE) | 14 | 1.5 |
| 6 | lifting gear with the block | 17 | 1.5 |
| 7 | crane beam | 325 | 1.3 |
| 8 | white pump | 80 | 1.2 |
| 9 | upper pipe | 58 | 1.1 |

- For comparison, 50 cm of concrete wall is about 1200 kg/m² seen from the inside. The walls and the floor remain far more important than any of these objects.
- The rack and the stand are both at arm B. The room is therefore not symmetric between the arms.
- The spill trays are light, but they are hydrogen close to the chambers. For thermal neutrons they count more than their mass suggests.
- The upper pipe stands in the beam. Its flanges and window matter for the halo, which this ranking does not describe.
- The yellow cylinder and the white drums are not ranked, because we do not know what they contain. If the mats are lead, the cylinder could be the heaviest object in the room.

## 6. What the photos cannot decide

- The wall thickness of the profiles, the thickness of the plates, and the alloy.
- The absolute height L of the station.
- What is inside the cylinder with yellow mats and inside the white drums.
- The material of the rusty block and of the window of the upper pipe.
- The exact position of the east wall and of everything along it. No solved photo looks east.
- A second crane beam on the south side. No photo shows that part of the ceiling.

## 7. Questions for Dylan

1. Was the height of the chamber centre or of the capsule above the floor ever measured with a tape? We find 1.55 m.
2. Where does L = 19.5 m come from? With a floor at 18.16–18.40 m, our height gives 19.71–19.95 m.
3. What is the rusty block on the profile in front of the west column, and what is it made of?
4. What is the long cylinder with yellow mats at the north wall, and are the mats lead?
5. What are the white drums in the north-east corner, and were they full?
6. Did the support frame go down by about 0.4 m between 29 June and 1 July?
7. Did the spill trays and the stand with the crates arrive together with the liquids, on 13–14 July?
8. Which profiles are the columns (maker, cross-section), and how thick are the plates with the holes?

## 8. Notes on the poses

- `rms_px` in `poses_room.json` is for 1800 px pictures, over the automatic points, with single residuals limited to 10 px. `approx` means few or no automatic points.
- `PXL_20260629_153439078` is not in `small/`. Its pose, from clicked points, is: camera (550, −11, −68), viewing direction (−0.867, −0.481, −0.131), up (−0.487, 0.873, 0.018), vertical field of view 78.7°.
- `0702_WA0003`, `0701_094517324` and `0707_0733*` can show reflections of people in the foil or legs. Check them before the viewer publishes them.
  `0810_073843910` shows a person on a ladder without the head.
