# r2_he3: helium-3 capsule line, nut and gas panel

Files: `changes.json` (4 parts dropped, 48 added, 4 strings adjusted), made by `make.py`. `room.html` and `parts.json` are the result.
Poses: `../poses/r2_he3.json` (five photos of 22 July). Overlay of the new parts on the photos: `check_overlay_model_on_photos.jpg`.

## 1. The nut
- **We see no nut at the top of the capsule.** The capsule narrows into a neck wrapped in carbon fibre, and a thin bright tube comes out of it (`best2_capsule_neck_no_nut.jpg`, 0810_071953439; also 0722_081059546, 081100684, 081055216, 081056955). The CAD and Geant4 have no nut there either.
- **The thick nut is about 0.5 m above the capsule**, at y = 496 to 559 mm, 63 to 69 mm east of the axis (`best1_nut_SITEC.jpg`). It is a hexagonal steel body with the print SITEC.
- Fit of the hexagon in three photos: 23.5 +- 0.8 mm across flats, 36 +- 1.3 mm long. The SITEC catalogue (04.2019) has adapters 625.2xxx with 24 mm across flats and 40 mm length in stainless 1.4571. The form and the size fit. The article number is not readable.
- Order from below: 1/8 inch tube (3.2 mm), gland nut of 17 mm across flats (13 mm visible), body, small gland (11 mm visible), 1/16 inch tube (1.6 mm).
- Mass 0.18 kg of stainless steel, computed from the shape (the old part had 0.17 kg).
- Contradiction: Dylan remembers the nut at the end of the capsule. The neck looks thicker in the photos than in the CAD (10.6 +- 0.8 mm against 8.8 mm in one fit) and 8 +- 4 mm longer. It could be the thing remembered, but it is wrapped fibre, not a nut. I did not change the capsule. An earlier width reading in 0810_071953439 gave 8 to 9 mm, so the two readings do not agree.

## 2. The line
- **Coil** (SITEC body to capsule): centre line fitted in five photos of 22 July, 1 to 2 px, +-4 to 6 mm per axis. It has about 3.5 flat turns and 0.79 m of tube. The old part had six turns and 1.10 m.
- Relative to the beam axis: only the last 85 mm of tube, between y = 15 and y = 85, is within 20 mm of the axis. Higher up the coil stays at 25 to 80 mm from the axis, on the north-east side. The nut is about 65 mm from the axis.
- The photos give the capsule centre at (-15.8, -28.4, -1.6). The tracks give (-12.2, -35, -5.7). The difference is 4, 7 and 4 mm, within the errors of the photo fit. The track pose is kept, and the lowest 340 mm of the coil are shifted by up to 9 mm to meet it.
- Material: aluminium, from Dylan's note of 15 October. The photos cannot tell aluminium from steel. The bore of 1.6 mm is assumed.
- **Upper line**: 1/16 inch, from the SITEC body up to the panel, y = 559 to 1999. It moves from 69 to 265 mm east of the axis, and passes at the edge of the flange at y = 1105. The bend there is chosen to clear the flange; it is not measured. Depth error above y = 900: about 30 mm.
- Between y = 1500 and 1840 the line passes a white plastic block, two yellow rods and three red-brown rings. Their purpose is not known.
- **What carries the weight:** the thin tube. In 0810_073846167 the body, the coil and the capsule hang from it alone. The four black strings go to the frame corners and steady the line sideways (inferred). The knot moves to (16, 372, 49); it was at (16, 385, 52).

## 3. The panel
Seen (0810_072329293, 072330385, 072331838, 073848370, and on the floor in 0810_091300525):
- A grey metal plate, 137 +- 6 mm wide, about 830 +- 60 mm long, from y = 2000 to 2830, east of the upper pipe, 250 mm from the axis. It hangs on a hook and chain from the ceiling plate, and an orange ratchet strap goes round the pipe at its foot.
- A round flange of 122 to 132 mm at the foot, which fits a DN100 ISO-K blank. The helium tube leaves through its centre.
- Five dark green valve blocks, a SITEC block with red print, a pressure sensor with a black plug and a white cable, an L bracket with an orange lever, two small vacuum clamps, thin steel tubes.
- A blue bottle on the north edge, held by two perforated steel bands, with a brass valve. The label has the green diamond of a compressed gas that does not burn.

Inferred:
- The bottle is the He-3 bottle: same panel, same line, and it fits what Dylan remembers. The number on the label looks like UN 1046 (helium) but is blurred. No label that says He-3 is readable.
- The plate is aluminium and the flange steel, by their look. The bottle wall (6 mm aluminium) is a guess, about 1.4 kg without the valve. A steel bottle would weigh more.
- Bottle diameter: 68 mm in the hanging photos, where the plate hides one side, and up to 90 mm in the floor photo. Not resolved. Drawn with 68 mm.
- Dates: all photos of the panel are of 10 August. The white sensor cable is already at arm A on 17 July. The start on 15 July is assumed.

Total mass of my parts: 7.1 kg (before 4.3 kg). Nearly all of it is the panel, 2 m above the capsule.

## 4. Material near the capsule (grams, 22 July, centre of the capsule from the tracks)
| within | 5 cm before | 5 cm after | 10 cm before | 10 cm after | 20 cm before | 20 cm after |
|---|---|---|---|---|---|---|
| capsule aluminium | 13.3 | 13.3 | 13.5 | 13.5 | 13.5 | 13.5 |
| capsule carbon fibre | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 |
| helium-3 | 1.1 | 1.1 | 1.1 | 1.1 | 1.1 | 1.1 |
| tube (Al) | 0 | 0 | 0.9 | 0.9 | 3.8 | 4.1 |
| tape | 0 | 0 | 0 | 0 | 0 | 0.15 |
| Mylar of the chambers | 0 | 0 | 0 | 0 | 1.5 | 1.5 |
| **total** | **20.9** | **20.9** | **22.0** | **22.0** | **26.4** | **26.9** |

If the tube is steel, it is 2.7 g within 10 cm and 12 g within 20 cm.

## 5. Checks
- Overlays on five photos: coil, nut, knot, plate, valves and flange fall on their images. The lower end of the coil and the capsule are off by up to 9 mm because the track pose is kept.
- `check_model.py --all` on 20 July (run just before the end of the coil was moved up by 1 mm): ten contacts of my parts, all "within errors" (rods through their ring, tube in the capsule neck, tape on the tube, tube ends in their fittings). One gap: two rings, 9 mm from the line; they are carried by the rods.

## 6. Not done, and for other roles
- The second, loose chain on the north side of the panel (0810_072330385) and the white tape are not drawn.
- The sensor cable is drawn down to arm A only. Its depth there is assumed (+-60 mm).
- The aperture corners used for 0722_081100684 in `../poses/cables.json` work (clicks for AB, DA, CD) were off by 30 to 45 px. Use `../poses/r2_he3.json` for this photo.

## 7. Questions for Dylan
1. Is the SITEC body, half a metre above the capsule, the thick nut you remember?
2. Was the coiled tube aluminium or steel? It changes the tube within 20 cm from 4 to 12 g.
3. Was the blue bottle the He-3 bottle?
