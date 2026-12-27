# Round 2, 27 December 2026

Dylan looked at the model of the first review and sent remarks. Two agents worked on them, and the B4C target was measured again.
The corrections are in `../../changes/r2_he3.json`, `r2_bottles.json` and `r2_lead.json`. Paths to photos point to the laptop, and the photos are not public.

- **Helium line** (`helium_line.md`). The thick nut is a hexagonal SITEC adapter about 0.5 m above the capsule. No nut is seen at the capsule itself.
  The panel with the valves and a blue bottle hangs beside the upper pipe, 2.0 to 2.8 m above the capsule. Dylan confirms the nut and that the blue bottle held the helium-3.
- **Expansion bottles** (`bottles_and_mesh_boxes.md`). A metal tube runs from the cell to a square plastic bottle. One bottle (A) was measured and copied to the other three.
  A looks about 3/4 full on 14 July. The other three are drawn half full, which is an assumption.
- **Mesh circuit boxes** (same file). All four chambers have a box from 10 to 14 July. After 21 July only A and C have one in the photos we have.
  Dylan thinks this is probably right.
- **B4C target of 14 July.** The first review put it at y = -262 mm. **That was wrong.** The estimate used the parallax between photos taken from almost the same place.
  The target is also mirrored in the window foils of the chambers, which gives a second line of sight. The foils bulge inwards by about 10 mm under the gas pressure, so they
  were fitted as curved mirrors, with 12 bolts of the pipe flange seen both directly and in the mirror (photos 0714_180724002, 0714_180726382, 0714_180727866).
  All converged fits put the target between y = -29 and +15 mm. We use y = -15 +- 25 mm, which agrees with the height of the capsule.
  Forcing -262 mm makes the fit cost 6 to 12 times larger. As a check, the fit gives the outer radius of the flange as 143.6 mm, and the model has 144 mm.
  The disc has a diameter of 64 +- 3 mm. `ntof_b4c_target` assumed the height of the capsule, which is right, and diameters of 50 and 100 mm.
- **White cap on the window flange** (9 to 14 July). It protected the thin window during work and was taken off before every beam (Dylan). It is no longer in the model.
- **The 33 mm square in the window neck** is almost certainly not an object. The vacuum pulls the thin window into a small concave mirror, and the square is the opening
  between the four chambers. It is turned like the chambers in every photo. It is no longer in the model.

- **Two lifts** (Dylan). One holds the helium-3 bottle and its line, east of the upper pipe. The other is at the west column, on the side of the gas and HV panels, and moves
  the structure of the experiment up and down. Therefore the west side of the frame hung on that lift, as the model has it.
  Both lifts were set when the helium-3 target went in and were not moved after that (Dylan), so one fixed height is right for the helium-3 run.
  On 29 June, before that, the west carriage hung about 0.4 m higher. This has no effect on the helium-3 data.

Still open: the inside of the lower pipe (lead, which collimator), the material and thickness of the MArEx target, the metal of the thin helium tube (aluminium is assumed; steel would give 12 g instead of 4 g within 20 cm of the capsule).
