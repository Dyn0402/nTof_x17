# Inventory: photos against the model

Tables: `photos.csv`, `objects.csv`, `match.csv` (same folder). Frame: mm, +y up, +x north, +z east. Times are local (UTC+2).

## What was checked

- All 96 photos in `small/` were opened one by one. In `small_extra/` (136), 6 were opened one by one, 30 were seen on enlarged contact sheets, and 100 only as thumbnails. Those 100 are marked SKIPPED in `photos.csv` (gauges, notes, screens, lab parts). Nothing in them was checked.
- The viewing and the rows of `photos.csv` for the 96 + 6 photos were finished before the model was opened. `objects.csv` was merged AFTER the model was opened, and some of its sizes are given as "agrees with the model". It is therefore not a blind list.
- Every one of the 640 parts is assigned to a group in `match.csv`. The verdict is per group, from overlays and renders of a few photos, not per part.
- Not read: `research/FLUKA.md`, `LXPLUS.md`, `SHIELDING.md`, `WEB.md`.

## How the list is ranked

The order is my judgement of mass times closeness, and then of how visibly wrong the object is. The photos do not give masses. The only masses below are those of the model. No mass is given for a missing object: the owning role has to derive it.

"Rays" means a pixel in a solved photo intersected with an assumed plane, or two photos triangulated. "Count" means counted in the photos.

## Ranked list

| # | Object | Owner | Problem | Estimate and basis | Best photos |
|---|---|---|---|---|---|
| 1 | Spill bin at B | bins | Does not exist. The model has four bins, the photos show three (A, C, D). The rack is at B. | delete `photo_spill_b_grate`, `photo_spill_b_tub` | 0810_091300525, 0717_090049294, 0810_071929667 |
| 2 | Spill bins at A, C, D | bins | The model has a floating slab and a 5 mm bottom plate. The real ones are open black plastic tubs with side walls and a rolled rim. A yellow insert sits just below the rim (5 x 9 holes, finger cut-outs). | A: rim y about -620, bottom about -760 to -780, about 580 x 380 mm (rays, +-25 mm). Wall thickness not measured. | 0810_091300525, 0810_073846167, 0717_090049294 |
| 3 | Chamber ribbon cables | cables | Missing. The largest cable mass near the chambers. | about 50 mm wide. Labels run to 16 per chamber, so 64 if all four are equal (inferred). From the chamber edges down inside the frame, then below B to the rack. | 0701_094514086, 0810_071953439, 0717_090052115 |
| 4 | Brown and black coax | cables | Missing | more than 100, OD 3-5 mm, bundles 40-80 mm (by eye). Down the corner posts, densest between B, rack and stand. | 0723_080251836, 0810_071935024 |
| 5 | Stand and upper crate | cables | Wrong place, angle and size (model: 27.7 kg per crate). | Front top corners (-1000, 66, -491) and (-859, 36, -724), from two photos of 10 Aug, miss 1-4 px. So the front is 272 mm wide (model 440), turned about 31 deg, its centre 210 mm further south and its top about 95 mm lower than the model face. | 0810_072331838, 0810_072343175, 0810_072340927 |
| 6 | INFN plates and boards | arms | Wrong count, size and height. | Boards: A 1 up + 1 down, C 1 + 1, B 2 + 2, D 2 + 2 (12, as in the model, but the model has 1 + 2 on every arm). Plates about 440 x 90-100 mm (model 406 x 64 and 392 x 71). The lower ones are 45-75 mm higher than the model y = -480 (rays, plane assumed). | 0717_090101882, 0717_090103138, 0810_071935024, 0810_071940926 |
| 7 | INFN gamma-flash boxes | arms | Missing | 4 Al boxes, about 160 x 100 x 50 mm (against the 30 mm profile), on the top corners. SE one at (-373, 432, 337), two photos, miss 9-14 px. | 0810_072331838, 0810_071937856, 0710_154212949 |
| 8 | Expansion bottle of C | arms | Wrong side of the neck. | Real one is north of the neck. Mirrored about the neck at x = 17: x about +138 (inferred), model -104. | 0810_071935024, 0717_090025653 |
| 9 | Foil on all four bottles | arms | Missing. Drawn black. No liquid in the model. | about 130 x 185 mm in the foil. Bare on 14 July, foil by 17 July. Filling level not visible. | 0717_090359234, 0810_072340927 |
| 10 | He-3 capillary | cables | Model: straight rod on the axis. Real: zig-zag of about 6 bends. In the beam. | 60 +-15 mm wide, y about 0 to 430 | 0722_081100684, 0810_072354818 |
| 11 | Liquid PMTs | arms | Model: glass cylinder. Real: Al flanges, black tube, 3-4 rods. | on A about 40 mm shorter than the model | 0717_090101882, 0810_071937856 |
| 12 | Grey bar on each liquid neck | arms | Missing | 17-20 mm wide, more than 180 mm long, 4 of them. Material not known. | 0810_071937856, 0717_090359234 |
| 13 | Red HV cables | cables | Missing | 8-12, OD about 8-10 mm, over the PMTs | 0810_072338902, 0717_090359234 |
| 14 | Blue SiPM wires | cables | Missing | OD about 1.5 mm, about 40 per wall (by eye) | 0717_090101882, 0722_081100684 |
| 15 | Gas tubes, filters, valves | cables | Missing | tube OD about 8 mm, 8 filters, 3 valves | 0810_072354818, 0701_094514086 |
| 16 | Plastic PMTs | arms | Model: empty plastic tube. About 20 mm too low on A. One tube of B is wider. | diameter 68 mm agrees | 0717_090101882, 0810_072340927 |
| 17 | B4C target on 14 July | pile | Drawn twice (`pf_target_disc` y = -468 and `target_b4c` y = -530). | one disc on one dark board | 0714_180724002, 0714_180726382 |
| 18 | White cap on the window flange | pile | Missing, in the beam line. | centre about 75 mm, seen 9 to 14 July | 0709_141823383, 0714_180724002 |
| 19 | Cable falls and patch-panel load | room, cables | Missing | bundles 100-200 mm wide, W column and NW corner | 0701_094514086, 0810_072331838 |
| 20 | Hose of the upper pipe | cables | Only the port stub is drawn. | steel bellows OD 40-60 mm, 3-4 m, north to the wall and down | 0810_072331838, 0810_072330385 |
| 21 | Second Al sheet in the pile | pile | One is drawn, at least two are seen. | larger than the 330 x 420 mm one | 0804_070913644, 0804_070921122 |
| 22 | Yellow-covered cylinder | room | Model mass is empty, no cradle. Large object. | OD 0.4-0.5 m, longer than 1.5 m, end face cream with a central hole | 0717_090050496, 0810_073843910 |
| 23 | Second, grey pump | room | Missing | about 0.45 m, at about (2000, -1300, 440) (one ray, height assumed) | 0810_072340927, 0702_WA0003 |
| 24 | Bubbler tray and flow controllers | room | Missing | tray about 0.8 x 0.35 x 0.2 m, W wall | 0708_165105139, 0810_072340927 |
| 25 | Instruments on the rack | cables | Drawn too large, one box for all dates (18.9 kg). | scope on 14 July, from 17 July a multimeter on a small supply | 0714_142714149, 0717_090103138, 0810_134537326 |

Lighter: hook, chains and bottom plate of the lifting gear, black clamps on the posts, black cords, earth braids, floor sheet N, tray bend NW, wire mesh, wall boxes. Ladders should stay out: they were there during access only.

## Dates

- Bins and liquid cells: first seen 14 July, as in the model.
- Bottle foil: absent on 14 July, present on 17 July. The model has no foil.
- INFN boxes: one on 7 July, four on 10 July.
- Stand: old place last seen 7 July, new place first seen 14 July, as in the model.
- `pf_cap_green` ends 6 July in the model. A white cap is on the flange from 9 to 14 July.
- Capsule line: first photo is 22 July. The model has it from 15 July. No photo confirms or excludes that.
- `photo_target_panel`: photographed on 10 August only. Its earlier presence is not shown by any photo.
- 10 August is the dismantling. The capsule was already lifted out and hung at A by 09:38, and the parts are on the floor by 11:13.

## What agrees

Liquid cells (tape in 0717_090359234, about 3 %), frame, SiPM walls, chambers, cross chamber, lower and upper pipe, columns, trays, and the kind of the pile pieces. The rail `frame_long_E` agrees within about 25 mm by rays. An earlier overlay looked 100 mm off, and the rays do not support that.

## Uncertain

- The crate corners were solved with photos of 10 August. Adding the photo of 17 July (0717_090101882) gives a miss of up to 48 px. Either the crate was moved in between or that pose is less good there.
- The third corner of the stand plate does not fit (miss 9 to 20 px), so only the crate front is reliable.
- Sizes "by eye" or "against the profile" have no formal error.

## Questions only Dylan can answer

1. What is inside the cylinder under the yellow mats at the N wall?
2. Were the expansion bottles filled, and how far?
3. Are the black corner brackets of the chambers plastic or anodised aluminium?
4. What is the rusty block on the lifting gear, and what is in the white conical drums?
5. Do the liquids of B and C have two readouts (the cable note of 14 July lists F and B)?
6. Was the stand with the crates moved between 17 July and 10 August?
