# Arms: detectors, clamps, INFN boards, inside of the square

Files: `changes.json` (7 dropped, 122 changed, 234 added), written by `mk.py`. Overlays with the result: `t/y.jpg`, renders: `t/s.jpg`.
Poses: `../poses/arms.json`, 18 photos, 1.1 to 5.2 px rms.
Arm coordinates: W outward, U along the wall, V = +y. "Neck coordinate" = distance from the cell centre along the neck.

## Photos used
- Solved and measured: 0717_090359234, 090101882, 090108619, 090103138, 090100588 (A); 0717_090050496, 090044738, 0810_071929667 (B);
  0717_090029148, 090032624, 090036084, 090034150, 090025653 (C); 0717_090012749, 090014984, 0810_071940926, 071937856 (D); 0710_154225069, 154228456 (inside).
- Looked at: 0702_WA0003, 0714_142714149, 142726690, 0722_081059546, 081100684 and the 0810_0723* set.
- Seen only on contact sheets, or not at all: 1 to 9 July, 23 July, 4 and 9 August.

## Is the model or the photo pose wrong on 0714_142726690?
Mostly neither. That photo was taken on 14 July at 14:27 UTC, before the swap. The liquid cells of A and D then stood inside, in front of the
plastics. The model drew the final order. The pose is also only approximate. In 17 July photos solved on the cell corners, the slab corners of
all four cells agree with the notebook within 2 to 5 mm. The measured positions stay as they are.
Two older poses are less good: 0717_090105779 is about 35 mm off at arm A, 0714_142714149 about 20 mm.

## What was wrong and is changed
1. **Order before 14 July, evening.** Plastics stood outside, at W = 462 +- 10 mm (paddle centre). The liquid clamps stood at W = 418 +- 15 mm.
   Both were measured on arm B in 0714_142714149. The other arms are assumed the same (`arm_early_*`, confidence "guess").
   The PMT tops on 10 July give 440 +- 15 mm, which does not agree well with 462.
   Logbook: cells of A and D on 13 July, B and C on 14 July, swap in the access 15:00-20:00 on 14 July.
   Dates have whole days, so 14 July shows the state before the access. The final state, with the cells of B and C, starts on 15 July.
   This differs by a few hours from "B and C on 14 July". With 14 July the outer paddles and the final cells would overlap on that day.
2. **Plastic PMTs.** The lower rim of the housing is at y = 436 +- 5 (B, C, D); the model had 420. The necks are 16 mm longer. The housing of the -U paddle on B is a larger type.
   Glass, base and shield are added. They are not visible in any photo; sizes and masses are assumed.
3. **Liquid PMT.** The assembly ends 443 to 449 mm from the cell centre; the model had 495. Neck to 377, aluminium collar, black tube, four rods, end flange.
4. **White ring** is half a ring, bolted to a dark-grey bar. On D the bar is outside and the half ring inside; on A, B and C it is the other way round.
   The ring is at 337 mm on A and D and at 388 mm on B and C (the model had 331 to 337 on all).
5. **Expansion bottles.** The bottle of C was on the wrong side. Bare bottle 110 x 133 mm plus cap; the foil is absent on 14 July and present on 17 July.
   The tube from the cell to the bottle is added. The bottles look about 12 mm uncertain in place.
6. **Clamps** are placed per arm. They are now slotted blocks and no longer overlap the cell.
7. **INFN boards**: A and C have one board on each plate, B and D have two on each. Lower plates are at y = -431 to -440 (the model had -480). Upper plates stand at W = 353 +- 12.
8. **Chamber**: mesh, amplification gas and back foil added; the drift gas ends at the mesh. No chamber thickness or position was changed. I did not touch the board density.
9. **Funnel** of the cell: sloping side walls added; they were open.
10. `target_b4c` dropped, because it is a double of `pf_target_disc`.
11. **INFN gamma-flash boxes** at corners DA and BC added, 10 to 14 July. The cables role has drawn BA and DC.

## Inside of the square (within 200 mm of the capsule)
- From 15 July: capsule, capillary, four black strings from the knot at (16, 385, 52) to the frame corners (added), and the chamber windows. I saw nothing else.
- 10 to 14 July: the Marex target, a dark disc of 43 mm diameter at (14, -11, -20) +- 20 mm, on two crossed strings (added). Two photos agree within 3 to 5 mm.
  It hung about 25 mm beside the beam axis. Two paper tags near the knot are not drawn. The viewer's text for these days says "not drawn, size not recorded" and needs an update.
- Two loose blue SiPM wires with white plugs hang from C at (-64, 135, -159) and (-142, 120, -164) on 10 July. Not drawn.
- One flat earth braid per chamber on the upper edge, at U = 76 mm: added.
- The capsule in 0722 is at (-18, -19, -9) +- 11 mm, which agrees with the track pose.

## Contradictions, not resolved
- The foot of a paddle to the lower rim of its housing is 605 to 612 mm in two photos. The drawing gives 570. With the foot on the holder bar (top at y = -152) and the
  rim at 436, it is 588. I kept the foot on the bar.
- In the poses solved on the cells, the frame's top bar is 8 +- 6 mm higher relative to the cells than in the model. This is not significant.
- The upper boards are at W = 365 to 380 from several photos; the model had 348. How the plates are held there is not visible.
- Bottom clamps of D look about 11 mm lower than drawn.
- Liquid: 6.5 L (run report), 7.5 L (logbook), 4 L (handling procedure). The drawn volume gives 5.5 kg, which is 6.4 L.

## For other roles
- **bins, needed for the early state:** `hold_u_2_*` and `hold_u_3_*` stand where the plastics are now. Before 15 July they overlap the early cells and paddles.
  Give them `date_from` 2026-07-15. If wanted, add copies for 9 to 14 July, moved outward with the paddles (A 39, B 42, C 41, D 38 mm; assumed).
- **bins:** `hold_u_2` is about 800 mm long, not 600 (ends at U = -393 and 404 on A); its height is right (-151 to -184). Upper outward profiles are at y = 266 to 275, not 285. Their ends are at W = 525 to 545.
- **cables:** `cab_flashbox_BA` and `_DC` should be absent from 15 to 20 July: the logbook takes the mesh circuits off on 14 July and has them on again on 21 July, and the 17 July photos show no box.
  I measure their centres at (-341, 381, 350) and (361, 381, -350), the file has (-374, 383, 355) and (374, 383, -355).
- **cables:** some cable paths pass through the early cells of A and D and through the upper INFN plates of A, C and D (up to 81 cm3, `ovl.py`).
- **cables, he3:** my re-run of the physics script gives the hexagonal body from (5, 508, 70) to (-4, 577, 79). The model had it at y = 468.
- **pile:** the Al arm that held the B4C disc on 14 July is seen in 0714_180726382.
- Older overlaps in the chamber CAD boxes remain: support plate with corner brackets (up to 1.6 cm3), SHV box with board (0.4 cm3).

## Questions only Dylan can answer
1. Were the expansion bottles filled, and how far? No level is visible on 14 July. The liquid in them is not included (at most about 1.6 L each).
2. How much liquid is in each cell: 6.5, 7.5 or 4 L?
3. Did the plastic PMTs (XP2982) have a magnetic shield, and which base?
4. Which PMT is on the liquid cells, and where is its window? The model assumes 350 mm from the cell centre.
5. What was the Marex target made of, and how thick was it?
6. Were the paddles of A, C and D at the same depth as on B before the swap?
7. Are the black corner brackets plastic or anodised aluminium?
