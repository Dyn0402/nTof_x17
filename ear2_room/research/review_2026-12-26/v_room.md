# v_room: review of the hall, the pile and the beam line

Changes: `changes.json` (1 dropped, 44 set, 47 added, ids `vr_`), made by `mkch.py`. Trial build: `room.html`, `parts.json`.
Renders against photos: `c/<photo>.jpg` (14 of them after the changes, in `r2/`; 4 repeated after the last small corrections, in `r3/`). Free views: `w/`.

**Photos compared with a render from the same place (32):** 0629_153439078, 0629_154854544, 0701_094514086, 0701_094517324, 0702_WA0003, 0707_073313731, 0707_073314942, 0707_073318604, 0707_162848536, 0707_164447075, 0714_142714149, 0714_142722875, 0717_090034150, 0717_090036084, 0717_090050496, 0722_081100684, 0804_070906233, 0804_070913644, 0804_070921122, 0810_071929667, 0810_071935024, 0810_071937856, 0810_071940926, 0810_071943424, 0810_072329293, 0810_072330385, 0810_072331838, 0810_072340927, 0810_072343175, 0810_073843910, 0810_073846167, 0810_073848370. The wireframe overlay was looked at for 11 of them, not for all. Also read: 0708_165113952, 0714_142718378, 0714_142726690, 0714_1807*, 0717_090044738, 0810_071932041.

## Agrees with the photos
Columns, top frame, upper pipe with its hose, trays, lamps, crane and pendant, yellow cylinder, tables, stand, west-wall box, chamber and flanges. The pile agrees to 10 to 30 px in the views of 7 July and 4 August.

## Fixed

| # | What was wrong | Now | Photos | Kind |
|---|---|---|---|---|
| 1 | The wire basket with the red and blue cables was drawn 0.8 m too close to the west wall (z = -1900) | z -945 to -1225, from the W column to x = 1670; the cable falls moved with it | 0701_094514086, 0810_072330385, 0810_072331838 (miss 0.8 to 2.6 px), 0810_073843910 | measured in photos |
| 2 | The lift carriage at the W column was floating: the tube existed only above the upper block | tube down to a bracket on the column (y about -900), second steel block (120 mm, 12.8 kg) with an Al plate; tube diameter 50 +- 8 mm (was 42) | 0629_153439078, 0810_071935024, 0810_071932041, 0717_090044738 | tube and plate: photo. Size of the lower block, material of the bracket: **guess** |
| 3 | The patch frame was a solid blue block | blue frame, grey patch panel in the upper 0.98 m, wall brackets, some wires of the wall mesh | 0701_094514086, 0810_072331838, 0717_090050496 | photo, by eye inside the old outline |
| 4 | The bent Al strip between the pile and the W column was missing | 75 mm high, 1 mm thick (assumed), about 0.5 m long | 0629_153439078, 0707_162848536, 0804_070913644, 0804_070921122 (miss 8 to 10 px) | photo |
| 5 | North wall: one valve only, hose end 80 mm off | tee, two hand valves, steel pipe up to the trays with its bracket | 0707_073314942, 0714_142722875 (they differ by 100 mm in height) | photo |
| 6 | Floor north of the pile: hoses ended in the air | black mat, KF tee with two valves, yellow coupling, hoses to the tee and to the grey pump | 0702_WA0003, 0707_073314942 | photo, heights assumed |
| 7 | Pumps had the wrong size | white pump 270 x 400 mm on red plastic; grey pump 340 x 480 mm, its label reads "XDS 35" | 0702_WA0003, 0707_073314942 | photo; masses assumed |
| 8 | Two targets in the beam on 14 July (Marex and B4C) | Marex ends on 13 July; the white cap ends on 14 July (on the 15th it overlapped the square object); the B4C disc no longer cuts its plate | 0714_180720945, 0714_180729209, logbook | photo |
| 9 | No pipe wall between the floor and the vessel lid (y -1510 to -1677) | pipe foot continued with the same radii | none | **guess** |
| 10 | Pump cart light grey and too wide; gas panel grey | dark cart 240 mm wide with two lamps; black panel with a red section | 0714_142726690, 0810_072340927, 0708_165113952 | photo |
| 11 | Post of the isobutane monitor looked like a brown spear | grey angle, 45 mm face to the north | 0804_070913644, 0707_162848536 | photo |
| 12 | Evacuation sign 0.2 m too far west; tray below the gas panel 0.2 m too long; plate and blue bottle on the upper pipe were one block | moved, shortened, split in two | 0629_153439078, 0810_071943424; 0714_142726690; 0810_072330385 | photo |
| 13 | Colour of the walls and the floor | cream and grey-green | several | colour only |

## Beam line
On 1, 14 and 20 July and 5 August every pipe, flange, window, collimator and dump part has its axis at x = z = 0. In the beam, according to the model:
- 1 July: SiMon foil, exit window, square object, green cap.
- 14 July: SiMon foil, exit window, white cap with its raised centre, B4C disc with its plate.
- 20 July and 5 August: SiMon foil, exit window, square object, capsule with its capillary and one string.

The lead blocks inside the lower pipe are an assumption of the model; no photo shows them. They stay outside the beam (r > 20 mm).

## Overlap and support check (`chk0.txt` before, `chk2.txt` after)
The check of the final parts leaves no overlap beyond the stated errors that involves a changed part, apart from the date clash of the white cap, which was then removed by its end date (not run again after that). `cab_hv_B2` through the lift bracket is within its error.

## Not fixed or unsure
- **SE column:** three photos (0810_071937856, 071940926, 071943424) put it 30 to 50 mm further east. 0810_073843910 and 0717_090050496 agree with the model. Not moved.
- **Upper lift block:** in 0810_071935024 it is about 40 mm away from the model. Its stated error is 50 mm. Not moved.
- **0717_090050496:** the pose is wrong for far objects (60 to 100 px at the basket and the patch frame). Do not measure the west side with it.
- **0804_070913644:** the lower frame beam covers the view in the render and is 230 px higher in the photo. The camera is very close to the beam. Either the pose or the beam height is off by some cm.
- **0810_073846167:** SE brown plate about 60 mm too far out, and a grey block near C3 that the photo does not show. Not identified.
- **June brown plate (0629_154854544)** reaches about 85 mm further west than in the model.
- **Al floor sheets:** a second sheet lies around the rack and west of the pile (0629_153439078, 0708_165113952). Outline not measured.
- **West wall:** rail `room_wrail_1` is about 0.3 m too short; a horizontal slotted rail and two yellow wall devices are missing (0701_094517324, 0810_072340927).
- **South end of the trays** in 0810_071940926: about 40 px off, while 0707_073318604 agrees.
- Not drawn: duct grilles, floor tape, sockets, phone, inner ring and rods of the ring frame, orange pump in the SW corner.
- On 29 June the lift carriage hung about 0.4 m higher than in the model (0629_153439078). Not drawn.

## For the other reviewer (detectors, frame, cables)
- 29 June: the lower frame is already there (0629_153439078), but all `frame_*` parts start on 30 June.
- 2 July: 0702_WA0003 shows INFN plates on A and B only; the model draws C and D too.
- `cab_earth_strap` is copper-coloured; the photos show a silver braid.
- `cab_hv_B2` passes through the new bracket `vr_lift_shelf` by about 40 mm and should go around it.
- The checker says that the walls, INFN boards and chambers (196 parts, 45 kg) hang 18 mm away from the nearest frame part from 20 July on: a bracket to the frame posts is missing (same before my changes).
- The thick cable bundles hide the pile and the target in many views.

## Questions for Dylan
1. Is the lower block of the lift carriage solid steel like the upper one? It is close to the B-C corner.
2. Is there a pipe between the floor and the vessel lid, and with what diameter?
3. Was the white cap left on the window during the B4C runs?
