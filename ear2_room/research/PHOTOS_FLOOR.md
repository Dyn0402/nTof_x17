# The lower beam pipe and the shielding pile, from the photos

Parts: `parts/photo_floor.json`, written by `parts/build_photo_floor.py` (101 parts, every number with its source).
Camera poses: `parts/poses_floor.json`. Check figure: `research/photo_floor_check.png`.
Frame: `SCHEMA.md` (mm, +y up, +x north, +z east, origin = station centre). Photo names carry UTC.

## Main results

| Quantity | Value |
|---|---|
| **Chamber centre above the hall floor** | **1.51 m**, ±0.01 (fit), about ±0.03 in all |
| Hall floor | y = −1510 |
| Top of the white Li-PE disc | y = −1445 ± 8, that is 65 mm above the hall floor |
| Top flange of the vacuum chamber, upper face | y = −546 ± 6, that is 963 mm above the floor |
| Joint between lower pipe and chamber | y = −887 ± 5, that is 623 mm above the floor |
| Top flange below the chambers | 345 mm below the lower edge of the aperture, 546 mm below the chamber centre |
| Pipe axis | x = 0.7 ± 4, z = −16 ± 7 |
| Lower pipe | outer radius 105 ± 2 (drawing 100.5, FLUKA 97) |
| Green slabs | 50 mm thick, 3 layers on most sides, up to 4 in August |

**The floor.** None of the three literature values agrees with the photos, if the chamber centre is at L = 19.5 m. They are y = −1340 (L = 18.16 m),
−1277 (18.223 m) and −1100 (18.40 m, FLUKA). The photos only measure the distance between chambers and floor. With these floor heights the chamber
centre would be at L = 19.67, 19.73 or 19.91 m. The photos cannot choose between a wrong floor height and a wrong station height.
The independent fit in `PHOTOS_ROOM.md` gives −1546 ± 50, which is consistent. The two fits share photos and the same chamber as scale.

**The pipe.** The visible pipe looks like the section in the addendum of November 2025 (p. 13). The distance between its two joints is
326 mm in the drawing and 328 mm in the photos. The heights above the floor differ by about 50 mm (drawing: 581 and 907 mm). This is
close to the 65 mm of the disc, so the drawing may count its heights from the disc. The talks put the chamber top 89 cm above the disc, and we find 90 cm.

**The shield planned for 2026.** The closed block of 40 cm BPE with 4 cm of lead on top was not there. We see a loose pile: two to four
layers of 50 mm green slabs (100 to 200 mm in all), white blocks, and single pieces of lead on top. The talks quote 20 to 30 cm for
"HalfBPEPb". The photos show less than that on the sides we can see.

## Scale and orientation

- The scale and the frame come from the aperture of chamber A: a square of 402 mm at z = 254 mm, known from the CAD. No tape measure is visible.
- We fitted 11 photos in one adjustment: 2 of 1 July, 4 of 7 July, 2 of 4 August, 1 of 10 August, 2 of 29 June.
  The input is points clicked in several photos, the circles of the flanges, and the outline of the pipe. The residuals are 2 to 5 px on 12 Mpx photos.
- The photos of 4 August do not show a chamber. They are tied through the marks on the frame beams, the pipe, the disc and the rings.
- North and east come from the arm letters. A is east. The marks on chamber A and the position of the rack confirm it.
- On 29 June the support frame stood about 33 cm higher than later. It was lowered before 1 July. The pile and the pipe did not move with it.
- Typical position error: 10 to 25 mm for "photo" parts. For "guess" parts see each entry, 30 to 80 mm.

## Items

Errors are on the position. "Both" means before and after 4 August.

| Item | Size (mm) | Where (x, z), top y | Error | Main photo | Confidence | Epoch |
|---|---|---|---|---|---|---|
| Li-PE disc, 4 sectors | radius 600, thickness not visible | (25, 20), −1445 | 15 / 8 | `0804_070906233` | photo, thickness from talks | both |
| Li-PE ring on the pipe foot | Ø 315 × 100 (talks) | on the axis, −1150 | 20 | same | front only | both |
| Chamber and ports | Ø 219 × 295 | on the axis | 7 | `0707_162848536` | drawing + photo | both |
| Green slabs E, 2 layers | front edge 580–600 | front at z = 575 and 593 | 15 | `0804_070906233` | photo | both |
| Green slabs SE, 3 layers | about 600 × 400 | corner (−342, 658), −1295 | 20 | same | top one photo | both |
| Green slabs SW, W, N | about 600 × 400 | SW corner (−524, −618), −1395 | 25–80 | `0629_154854544`, `0804_070913644` | partly guess | both |
| Green slab N, 4th layer | ≥ 408 × 247 | N edge x = 588, −1245 | 25 | `0804_070913644` | photo | after |
| White block "C3" | 310 × 101 × 62 | (185, 506), −1284 | 8 | `0804_070906233` | measured on all sides | both |
| 2 dark rings, NE | Ø 163, bore 44, height 48 | (414, 512), (571, 512) | 15–20 | `0707_162848536` | photo | both |
| Dark ring with pin | same | (245, 494) → (66, 418) | 15 | both sets | photo | moved |
| Dark ring, N | same | (310, 177) → (326, −6) | 15 | both sets | photo | moved |
| 3 dark rings, S and W | same | (−434, −27), (−511, −415), (−306, −395) | 25–40 | `0629_154854544` | photo | seen 29 June |
| 2 dark rings, W | same | (−300, −420), (−520, −520) | 80 | `0804_070921122` | photo, poor | after |
| **Grey slab A on C3** | 210 × 373 × 44 | (85, 358), −1240 | 10 | `0707_164447075` | photo | **before only** |
| **Grey slab B under the white brick** | 320 mm edge seen | (300, −75), −1200 | 30 | `0707_162848536` | size guessed | **before only** |
| **Grey slab C among the bricks** | 150–200 mm seen | (−15, −375), −1240 | 60 | same | size guessed | **before only** |
| Grey slab D in film, "CR-169409" | partly seen | (−330, −90), −1230 | 50 | `0629_154854544` | size guessed | seen 29 June |
| Brown plate N, taped | 400 × 275 × 40 | (530, −50), −1240 | 15 | `0707_162848536` | photo | moved in August |
| Brown plate under the gas monitor | about 300 × 280 × 30 | (330, 330), −1245 | 20–30 | same | photo | both |
| Brown plates SE | 1 large in July, 2 stacked in August | (−380, 380) → (−300, 200) | 25 | `0707_073318604`, `0804_070906233` | photo | changed |
| Brown plates S, SW, W | 300 × 300 | see the file | 40–60 | `0629_154854544`, `0804_070913644` | partly guess | mixed |
| 2 narrow grey plates, taped | 330 × 60 × 33 | (−535, 235), (−470, 220) | 25 | `0804_070906233` | photo | after |
| Wrapped bricks | 204 × 105 × 50 on the one measured | around the pipe | 30–60 | all | others guess | mostly moved |
| White painted brick | 195 × 90 × 55 | (333, −167) → (223, −157) | 15–40 | `0707_162848536` | photo | moved |
| Dark green bricks | 200 × 100 × 50 assumed | N and NW of the pipe | 40–50 | `0804_070913644` | guess | moved |
| Pumping line, valve, gauge | KF40 assumed | from the pipe foot to (455, 165), y ≈ −1070 | 15–20 | both sets | photo | both |
| Steel hose | Ø 50 | north, then on the floor | 30–150 | `0707_162848536` | partly guess | both |
| Isobutane monitor SGDGA-01649 | plate + post + head | (390, 375) | 8–20 | same | photo | both |
| Bent metal sheet | about 330 × 420 × 2 | x ≈ −60, z 90 to 420 | 25 | `0707_164447075` | photo | both |

The spill trays, the hall floor and the columns are in `photo_room.json`. The support frame and the capsule are in `setup.json`. They are not repeated here.

## The window and what hangs above it

| Date (local) | What the photos show |
|---|---|
| 29 June – 1 July | Green plastic cap "Protection sample holder" on a small neck with orange film |
| 7 July | The cap is gone. Small foil or plate inside the opening |
| 10 July | Round flange with a dark opening of about 66 mm. A tag hangs on a wire above it. The logbook has a target on strings that day |
| 14 July, evening | A dark square plate (about 150 mm) with a grey disc of 120 mm lies on the flange. The logbook calls it B4C, out on 15 July |
| 15 July – 10 August | ³He capsule on its wire |
| 22 July and 10 August | A raised ring with orange film around it is on the flange. A small square object is inside, not identified |

The same large flange is there in all photos from 10 July on. What changed is the small piece on it. We do not know the window foil itself.

## Mass of the pile

| | Before 4 August | After 4 August |
|---|---|---|
| Lead on the pile | 640 kg (330 from "photo" parts) | 410 kg (260 from "photo" parts) |
| – of which grey slabs | 150 kg | 0 |
| – of which narrow grey plates and bar | 4 kg | 19 kg |
| – of which brown plates | 210 kg | 155 kg |
| – of which wrapped bricks | 180 kg | 140 kg |
| – of which loose rings | 74 kg | 63 kg |
| – of which painted bricks | 23 kg | 38 kg |
| 5 % BPE (green slabs and C3) | 118 kg | 123 kg |
| Li-PE disc (110 mm assumed) and ring | 119 kg | 119 kg |
| Lead stack inside the pipe (drawing, not seen) | 96 kg | 96 kg |

- We estimate ±40 % on the lead. It assumes that all brown, pink, grey and painted pieces are solid lead. No photo proves this.
- The value before 4 August joins the views of 29 June and 7 July. A piece that moved between these days may be counted twice, so 640 kg may be too high.
- After 4 August the west and south sides are seen less well, so 410 kg may be too low.
- Therefore the difference of 230 kg is not a measurement of what was removed. Four slabs of the size of slab A (39 kg) are about 155 kg.
- We estimate ±30 % on the BPE, because the inner edges of the slabs are hidden. A 220 mm thick disc doubles the Li-PE.

## What left on 4 August

Three bare grey slabs of 7 July are missing on 4 and 10 August: A on the C3 block, B under the white brick, and C among the pink bricks.
They are very likely three of the four slabs in the logbook. The fourth is not certain. Slab D was seen on 29 June only, and no later photo shows
its place well. The large brown plate on the SE side of 7 July is also a candidate, since two smaller plates lie there in August.
The green slabs on the east side, C3 and the two rings NE did not move. The ring with the pin, the ring on the north side, the painted bricks and the brown plates did.
The photos `0804_0709…` UTC were taken at 09:09 local time, after the beam stop at 08:45. They agree with 10 August where both can be compared.

## Hidden or not decidable

- The pipe below y = −1150, its lowest flange and the bellows. These come from the drawing.
- Whether the lead collimator was in the pipe. The loose rings have the size of its blocks.
- The thickness of the Li-PE disc, the inner edges of the slabs, and gaps in the lower layers.
- Everything on the west side in July, except from 29 June. In July white plastic pieces lie under the brown plate N, and they are not drawn.
  A second green stack on the south side (29 June, near (−560, 50)) is also not drawn separately.
- The content of every wrapped or painted piece. Whether the green and white PE has 5 % or 1.5 % boron.
- Some drawn pieces overlap by 10 to 50 mm because of the position errors. They must be moved apart before a Geant4 geometry is made.

## Other parts to drop when this file is used

`fluka_pipe_low*`, `fluka_pipe_foot*`, `fluka_plug_lipe*`, `web_lipe_disc`, all of `shielding_talks.json` and all of `lxplus.json` describe the same objects.

## Questions for Dylan

1. Was the height of the capsule or of a chamber above the hall floor measured with a tape? We find 1.51 m.
2. Where does L = 19.5 m for the station come from? With the known floor heights our result gives 19.67 to 19.91 m.
3. Which four slabs went out on 4 August, what size were they, and what was put in their place?
4. Are the dark rings lead? Were they spare, or were they taken out of the pipe? Which collimator was in the pipe during our run?
5. What is in the brown plates (material and thickness)? Are the dark green and white painted bricks lead?
6. What is the small square object in the ring on the window flange from July on, and what is the window made of?
7. Did anybody take pieces off the pile between 29 June and 7 July? One green slab was discussed on 29 June.
