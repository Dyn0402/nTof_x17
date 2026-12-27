# Room: photos against the model

Frame: mm, +y up, +x north, +z east. "Rays" means a pixel met with an assumed plane. Files: `changes.json` (81 new parts, 29 changed, 9 dropped), written by `gen.py`. New poses: `../poses/room.json` (7 photos).

## What was checked
- Used for measurements: 0629_153439078, 0707_073314942, 0707_073318604, 0717_090025653, 090029148, 090032624, 090034150, 090036084, 090049294, 090050496, 0810_071929667, 071937856, 071940926, 072329293, 072330385, 072331838, 072340927, 073843910, 073846167, 073848370, 091300525, and 0708_165105139 for the tray.
- **Seen only as thumbnails, not opened one by one:** 0702_*, 0709_*, 0714_1740* and 1807*, 0723_1456*, 0809_*, and most of 0708_*.
- 8 photos were fitted together (points on the column plates, floor tape, wall signs), rms 1.0 to 2.9 px. New: 0810_073848370 and 0629_153439078. The pose of 0810_073846167 was thrown away: its focal length came out at twice the camera's value.
- The views to the east and south use the poses of the arms role, corrected on the column holes. 0810_091300525 (east wall) has **no pose**. Everything on the east wall is placed by eye.
- Result compared with 0810_072331838, 072330385, 071940926 and 0717_090034150 by overlay, and with the first two in the 3D view. Within about 20 px near the W column, trays and pipe. 30 to 60 px at the outer ends of the top beams and in the poses of the arms role.

## What was wrong, and what changed
1. **Columns.** The plate back is 36 +-8 mm behind its face (was 20 mm, assumed). The profile is 180 +-10 mm deep with two slots 90 mm apart (was 171). Mass 29 +-6 kg/m, from catalogue values of two 90 x 180 mm profiles (11.6 light, 17.2 heavy). A column is now 190 kg with its plate, before 176 kg. The physics role gives 23 to 34 kg/m, which is the same range. Maker not found.
   - One contradiction: in 0810_072329293 I had counted three slots on the back face, which does not fit a 90 mm grid. Not resolved.
2. **Top cross member.** It went through the W column. Its corners triangulate behind the column (z -1290 and -1470). Now 90 x 180 mm behind it. The two side beams end at the columns and at the cross member.
3. **Lifting gear at the W column.** Two vertical profiles, not one, 45 x 45 mm (a square of 40 to 50 mm fits two photos). Added: Al cap, hook block, hook, three chain strands, the channel pieces that hold the hoist. The rusty block stays solid steel, 11.8 kg. No photo shows whether it is hollow.
4. **Trays.** Six solid boxes replaced by three open ladder trays with rails, rungs and wide bends at the NW and SW corners. The steel is 41 kg per level. The cables in them are a separate guess (8 and 2.6 kg/m, uncertain by a factor 2).
5. **East ventilation duct was missing.** Diameter 410 to 440 mm, y = 2620, along the east wall, bent into a round flange on the south wall. The west duct also ends on such a flange.
6. **Crane beam** refitted with three photos: lower edge y = 3303, about 310 mm wide. HEA 300 (88 kg/m) assumed. Added: hoist, hook, control on its cable. The crane can move, so their place holds for 17 July only.
7. **Yellow cylinder.** Diameter 430 to 480 mm, axis at (1800, -1200), west end z = 2370, 70 mm above the floor, on cradle plates. At least 1.5 m long. Content (PE) and mats (lead wool) are guesses.
8. **Upper pipe.** There was a gap of 36 mm to the pipe in the roof. Closed. The other pipe parts join. The ceiling plate is an octagon, 1020 mm across.
9. **Ceiling height.** 5.50 to 5.55 m, from the NW corner in three photos of 10 August. 5.9 m would be off by 43 to 86 px.
10. **White drums.** One solid PE cone of 434 kg replaced by two empty shells on pallets, NE corner.
11. Added: open tray with flow controllers below the gas panel, grey pump at (1960, -1358, 450), floor sheet along the north wall, electrical boxes, wall rails, table legs, evacuation plan. The ring frame is larger (about 1.7 m).
12. **Floor hole.** Opened to radius 610 mm about (25, 20), the centre of the Li-PE disc, down to y = -1665 (bottom of the disc). Centred on the beam, 610 mm would still cut the disc. Below that, FLUKA's 500 mm hole is kept. The step is an inference. No floor sheet or column foot reaches the disc; the floor tape is not drawn.

From the lead's list: the cylinder, the grey pump and the tray are confirmed and added. The target gas panel is indeed photographed on 10 August only. This is now in its note, and the dates were left. Ladders were left out, since they were there during access only.

## Uncertain
- Al block masses of all profiles: +-20 %.
- East duct z +-200 mm. The bend of the west duct is not visible, so its shape is copied from the east one.
- Table 1 and 2, sector plates and drums: +-0.2 to 0.4 m. Electrical box on the east wall: +-0.6 m.
- Tray bend radius and south end are read by eye. In 0810_071940926 the south end is 60 px higher than drawn.

- Carrier of the wire basket: not seen, so the basket hangs free in the model. Tray brackets are drawn at assumed places.
- Overlap check with `checks/check_model.py` (20 July): no error in a part of this role.

## Seen, not drawn
Bars and bolts around the column feet, triangular brackets of the top frame, pipe tie rods, the flange pair below the ceiling and the pulley, wire ropes and shackles, duct grilles, wire-mesh panel behind the patch frame, inner ring and rods of the ring frame, second plate at the east wall, door fittings, fire equipment, sockets, floor tape.

## For other roles
- Cables: the basket underside is at y = 950 to 980, and the falls should start there. Tray cables are in my file; do not add them twice.
- Physics: the direction from the capsule to the lift block depends on the assumption that the block is solid.

## Questions only Dylan can answer
1. What is in the cylinder under the yellow mats, and are the mats lead?
2. Is the rusty block of the lifting gear solid steel?
3. What is in the white drums?
4. Was the target gas panel at the pipe during the whole run?
5. Which profile are the columns (maker, or kg per metre)?

## Check against the other roles
Built with the changes of pile, arms, cables and this role together (1080 parts, `all.json`) and run through `checks/check_model.py` for 20 July, overlaps only. No part of this role overlaps a part of another role by more than contact. The three errors left are listed in `chkall.txt` and do not involve this role.
