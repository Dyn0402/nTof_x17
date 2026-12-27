# r2_bottles: expansion bottles, cell swelling, mesh circuit boxes

`changes.json`: 94 dropped, 4 changed, 274 added (ids `b2_`). Generator: `gen.py`. Fits: `fit.py`, `fit2.py`, `fit3.py`, `boxfit.py`.
Photo beside render: `p/k1.jpg` to `p/k7.jpg`.

## A. Expansion bottles

- **Dylan is right: a metal tube goes to a plastic bottle.** Order on A and D: carbon stub in the seam of the cell, bare metal tube
  (6 to 7 mm), 90 degree push-in elbow with red collars, short vertical metal tube, push-in fitting in the middle of the bottle bottom.
  On B and C the port points straight up, so there is no elbow. Aluminium is inferred from the C6D6 cells (`C6D6_handling.docx`, "Al tube").
- **Bottle:** white translucent, square with rounded corners, 86 +- 4 mm wide, about 151 mm high (bottom to lid), screw cap 56 mm.
  It is measured on arm A only (0714_142726690, 0714_142722875). B, C and D are drawn with the same bottle. HDPE is by look. The wall (1.5 mm) is assumed.
- **Holding:** on A and D a flat dark bar runs up along the bottle, with two cable ties round both. The bar was too short in the model.
  It is extended to y = 245 (assumed end) and moved up to 20 mm to touch the bottle. The ties are not drawn. On B and C the holding is not visible.
- **Level:** on A (14 July) a brightness step is seen in two photos, about 82 mm above the bottom (3/4 of the body). This supports
  "the bottles were filled". On B, C, D the level is not visible: half full, assumed.
- **"Filled halfway" is not in `LS_handling.docx`.** Both copies are identical and never mention an expansion volume. `LEDGER.md` attributes it
  to that procedure. The only text on an expansion volume is in `C6D6_handling.docx`, and it asks that the end of the Al tube stays immersed. The ledger line should be corrected.
- **Height:** the bottles of B and C are above the body and funnel of the cell. The bottles of A and D start about 75 mm below the top of the cell and end about 75 mm above it.
  The level seen on A (y = 231) is just above the top of the liquid in the cell (y = 224).
- **Foil:** absent on 14 July 14:27 UTC, present on all four on 17 July and 10 August. Its mass is assumed (three layers of 0.015 mm).
- **D is about 13 mm lower in the photos than drawn** (elbow at y = 86, not 100). It is drawn connected to the cell of the model, so the cell of D may be about 11 to 13 mm too high there. Not verified.

## Cell swelling (drawn, confidence "guess")

The swelling is clearly seen in 0717_090359234 and 0810_071937856. Its size is not measured. It is drawn as in `LEDGER.md` and the MX17 Geant4 model: two half-ellipsoids
with a 12.5 mm peak, which is what 6.5 L needs. Each is five discs of 2.5 mm, and the flat part is 16 mm. The mass of the liquid in a cell stays 5.0 kg (5.5 kg with funnel and neck).
The liquid in the bottle is added to that. If the 6.5 L includes the bottle, the total is too high by 0.3 to 0.5 kg per arm.

## B. Mesh circuit boxes

One type everywhere: a light grey extruded aluminium box, label "INFN Milano, Gamma-Flash Recovery Rev.03", D-sub supply plug and small coaxial connectors on the ends.
Size from a joint fit of 8 photos: **67 x 31 x 104 mm (+- 5)**. The D-sub flange (31 mm) gives about 58 to 60 mm for the long side of the panel, so the small size holds. The model had 100 x 45 x 165 and 40 x 73 x 113.
The box stands upright on the outer face of a frame post, on a back flange. Corner BA carries the box of A (tag "MGAS BOX A"), DC that of C, BC that of B, DA that of D.
B and D follow from the four-fold symmetry of the mounting.

| Date | A (BA) | B (BC) | C (DC) | D (DA) | Evidence |
|---|---|---|---|---|---|
| 5 July evening to 8 July | yes, 55 mm lower | yes, partly hidden | no | no | 0707_073314942, 0707_073313731; logbook 5 and 8 July |
| 9 July | no | no | no | no | 0709_141823383 (all four corners bare) |
| 10 to 14 July | yes | yes | yes | yes | 0710_154225069, 0710_154212949; logbook 10, 11, 14 July (off at 15:00 on the 14th). On 14 July only A and D are in a photo |
| 15 to 20 July | no | no | no | no | photos of 17 July (supply plug hangs loose at BA); logbook "no mesh circuit" |
| 21 July to 10 August | yes | no | yes | no | logbook 21 July (A and C only); 0722_081055216 (BC bare); 0810_071929667, 0810_071937856, 0810_072338902, 0810_072347028 |

- **Contradicts Dylan:** "each MM should have one, mounted most of the time" holds for all four chambers only from 10 to 14 July. For A and C it also holds from 21 July to the end.
- **Contradicts the logbook:** the removal planned for 27 July did not include the boxes of A and C. On 10 August both are mounted, with the supply plug off and a thin cable still connected.
  No photo between 23 July and 9 August shows a corner, so "mounted throughout" is the simplest reading, not a measurement.
- The boxes of 3 and 4 July (logbook, A and B) are not drawn: no photo, and they were exchanged on 5 July.
- The inside was never photographed. One circuit board is assumed. The mass is 0.16 kg from the drawn walls (it was 0.6 kg).

## Checks

- `build.py --changes`: 1697 parts. `check_model.py --all` on 7, 10, 14, 20 July and 5 August: no new pair outside the stated errors.
- Small overlaps within the errors: the box of D on 10 to 14 July touches three HV cables of arm A (`vs_cab_hv_A_*`, up to 5 mm deep), and the shoulders of bottles A and D touch the bar `hold_w_2`. The cables belong to another layer and should be moved by about 15 mm.
