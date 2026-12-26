# Role cables: findings

Files: `changes.json` (written by `make.py`), `tables.json`, `room.html`, `../poses/cables.json` (3 poses of 22 July). Frame as in SCHEMA.md, mm.
Nothing in the repository was changed.

## What was checked

- Rack, stand, crates, cables, gas and the helium line in about 40 photos at full size or as crops. The rest of the set was not opened for this role.
- Rack: own fit of five photos of 1 to 7 July with one radial distortion term. Overlay in 0701_094517324, 0707_073318604, 0714_142714149, 0810_072331838, 0810_072343175.
- Stand crate and mesh boxes: two photos of 10 August. Helium body: three photos of 10 August, and own fit of four photos of 22 July.
- Overlaps: `ovl.py` samples every cables part against all others on common dates. The lead's `check_model.py` was run once, on an earlier version, not on the final one.

## What was wrong, what changed

1. **Rack.** It was a solid box of 451 x 1027 x 658. It is now an open aluminium frame with blue steel side and top panels, a black plinth, DREAM crate, NIM crate, Delta supply, power strip,
   network switch and cable coil. Size 600 (along z) x 540 +- 40 (depth) x 969 high. Top at y = -541 +- 20, front at x = -715 +- 25, middle at z = -212 +- 40, turned by 4 +- 2 degrees.
   The width of 600 is assumed as standard; the free fit gave 611 +- 21. The masses of the contents are estimates (about 58 kg together, +- 11).
2. **Instruments on the rack.** Oscilloscope 14 to 16 July, laboratory supply and beige multimeter from 17 July, green MCX board from 3 July. The end date of the oscilloscope is the first photo without it.
3. **Stand.** Front top corners of the upper crate: (-1000, 60, -490) and (-850, 45, -715), so 270 mm wide. This agrees with the inventory within 15 mm. The crate is turned by 34 degrees.
   The stand is turned and shifted with it. It starts on 13 July (logbook, relayed by the lead; I did not read it). The pose of 14 July is off by up to 70 px near the frame,
   but the crate, plate and rack fall on the photo within about 50 mm. I see no sign that the stand moved.
   The lower crate is an ORTEC mini crate on a second small shelf.
4. **Helium body.** Triangulated lower end (5, 504, 74) and upper end (3, 558, 70), miss 1-4 px, against (-5, 468, 10) in the model. My own fit of 22 July gives (-1, 485, 68) and (-11, 543, 73),
   +-6 mm; two of its photos are worse. The physics role has (0, 543, 74). All agree in x and z within 15 mm, so it is about 60 mm from the axis and out of the beam. It is 24 mm wide (model 34).
   The print reads SITEC, a maker of high-pressure fittings. The bore is not visible: 0.17 +- 0.04 kg.
5. **Capillary.** Now six turns (+- 1), 56 +- 15 mm wide. Outer diameter 3.2 mm (reads 3-4). It crosses the beam several times. Aluminium comes from the note quoted by the physics role; a photo cannot tell it from steel.
6. **Cables.** New bundles for the ribbons, SiPM cables, signal coax, red HV, earth, gas tubes, house cable falls and column W. Copper and plastic are one mixture with the mean density; the copper share is in each note.
7. **Upper-pipe hose.** Steel bellows, outer diameter 50 (40-60), from the pump port to the north wall, down and up to a valve.
8. **Mesh boxes.** Two, on corners BA (from 7 July) and DC (from 10 July), 100 x 165 x 45 mm. The arms role has the other two (`arm_flashbox_DA`, `_BC`, 10 to 14 July). So each of the four exists once.
   I projected the places of BA and DC into eight photos of 17 July. Both corners are visible and empty: BA in 0717_090101882 and 0717_090359234, DC in 0717_090012749 and 0717_090014984.
   So BA and DC are drawn in two periods, to 14 July and from 21 July. These two dates are from the logbook as quoted by the arms role; no photo I opened fixes them.
   My place and theirs differ by 33 mm (BA) and 13 mm (DC). The model uses the middle, within both errors (40 and 25 mm). The two box sizes (40 x 113 x 73 theirs) also differ; this is not settled.
9. **Brief.** "Few cables on 1 July" holds for the coax. The ribbon cables of all chambers are complete on 1 July (0701_094514086).

## Cable mass by region (from 14 July on, except one row)

Mass = count x linear mass x drawn length x slack. Errors are 1 sigma and come from count, length and linear mass.

| Region | Copper, kg | Plastic, kg | Total, kg |
|---|---|---|---|
| arm A | 0.55 ± 0.1 | 0.67 | 1.22 ± 0.22 |
| arm B | 0.81 ± 0.23 | 0.6 | 1.42 ± 0.29 |
| arm C | 0.49 ± 0.09 | 0.61 | 1.1 ± 0.21 |
| arm D | 0.93 ± 0.16 | 1.05 | 1.99 ± 0.33 |
| arm B to the rack | 1.71 ± 0.36 | 2.63 | 4.34 ± 0.93 |
| below the chambers, inside the frame | 0.44 ± 0.15 | 0.71 | 1.15 ± 0.38 |
| rack and stand | 2.03 ± 0.6 | 2.62 | 4.64 ± 1.34 |
| behind arm C, stand to patch panel | 1.85 ± 0.8 | 1.76 | 3.61 ± 1.55 |
| floor north-west and patch panel | 3.4 ± 1.07 | 3.57 | 6.97 ± 2.14 |
| first week only: floor north-west | 1.48 ± 0.65 | 1.65 | 3.13 ± 1.39 |
| cable falls, north-west corner | 5.2 ± 1.71 | 6.64 | 11.84 ± 3.9 |
| column W | 3.17 ± 0.85 | 3.76 | 6.93 ± 1.87 |
| services from the west wall | 0.0 ± 0.0 | 0.15 | 0.15 ± 0.05 |

The regions "below the chambers" and "arm B to the rack" are mostly ribbon cable: 64 cables of 70 +- 28 g/m with 27 g/m copper. No data sheet was found, so this linear mass is my estimate
from the size of the micro-coax. It is the largest single uncertainty near the chambers.

## Uncertain

- Routes are good to 80 mm where the bundle is seen and 200 mm where it is marked guess (patch cables behind arm C, HV of arm B, black mains cables). The gas exhaust tube is placed to 250 mm.
- Counts of thin cables are by eye, +- 35 to 40 %. The real cables are spread out, the model has round bundles.
- The linear mass of the 5 mm brown coax is from memory for RG58; no data sheet of the CERN type was found.
- Ribbon and signal plugs, SHV and BNC connectors are not included. They add metal that I did not count.
- On 10 August the south-east corner of the rack top lies about 100-150 mm further south than the model. The rack may have been moved shortly before. The model keeps the July place.
- The fan, the keyboard or laptop and small loose modules were not located and are not in the model. The black strings and the wire above the helium body are left out.

## For other roles

- bins: there is no spill bin at arm B. The ribbon cables pass through that place. Overlaps with `photo_spill_b_*` vanish when it is dropped.
- pile: `pile_bpe_sw_july` reaches 30-40 mm into the lower front profile of the rack (x -749 to -706, z -342 to -266). This is within the errors; the slab or the rack has to give way.
- room: `photo_blue_frame` (density 0.5) still says it includes the cable bundle. The falls are now separate parts, so its density should be lowered.
- bins: this file was tested together with the changes of pile, arms and room, not with those of bins (not there yet).
- arms: tested with their changes of 26 December. The bundles at corners DA and DC are routed round the early liquid cells and the INFN plates.
- lead: `cab_rack_panel1` and `photo_stand_new_mid` still touch by 3 mm.

## Questions for Dylan

1. Which ribbon cable is the blue one and which the grey (Hitachi or Samtec), and is a type number known?
2. Where did the 48 signal cables go: from the stand to the patch panel, as drawn, or directly from the arms?
3. Was the rack moved on 10 August before 09:23 local time?
4. What is the steel body marked SITEC on the helium line, a valve or a coupling?
