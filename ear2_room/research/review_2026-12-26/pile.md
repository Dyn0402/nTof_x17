# Pile, lower pipe, chamber: findings (role `pile`)

> **Corrected on 27 December:** the height y = -262 mm of the B4C target below is wrong. The target stood at the height of the capsule, y = -15 +- 25 mm, and the white cap was not in the beam. See `../round2_2026-12-27/README.md`.

Files: `changes.json` (13 dropped, 76 set, 46 added), `views.png` (plan and side views before and after 4 August), `overlay_*.jpg` (8 photos), `masses.txt`, `physcheck.py` (support and overlap test), `../poses/pile.json` (3 new poses).

## What I compared
- New camera poses solved: 0804_070921122 (west side, +-20 mm), 0629_153439078 and 0629_154854544 (south side, June; the second one +-50 to 110 mm).
- Overlaid with the corrected parts: 0629_154854544, 0707_073318604, 0707_162848536, 0707_164447075, 0804_070906233, 0804_070913644, 0804_070921122, 0810_073846167. Typical agreement 10 to 30 mm in August and up to 50 mm in 0707_162848536.
- Looked at without a new overlay: 0702_WA0003, 0709_141823383, 0710_154225069, 0714_1807xx, 0722_*, 0810_0723*. `dark_rings.jpg` is a montage of three photos already in the list. 0701_085650981, 0707_164851152 and 0708_* show the gas panel, not the pile. 0707_162652076, 0707_164444834, 0714_142722875 were seen only as small pictures: nothing new in them.

## What was wrong and is changed
1. **Heights.** Slabs ran 10 to 50 mm into each other, the ring and the pipe. Every piece now lies on something. `physcheck.py` tests five dates: no overlap above 2 mm. What it still lists as hanging is meant: the low riveted strip hangs on the large sheet, the square object is held by film, and the target is on its arm.
2. **West side.** In August there are four green layers, not three. Brown plate W lies on the fourth. `pf_bpe_n4` is dropped.
3. **Seven dark rings in both epochs.** Ring S was missing after 4 August.
4. **Hoses.** The upper hose goes in an arc north over the brown plate to the floor. The old path was up to 100 pixels off. A second hose comes out from under the north edge at floor level and was missing.
5. **Gas monitor.** In July it stood about 35 to 65 mm west of its August place (two photos differ by 60 mm).
6. **Added:** white plastic crate under brown plate N (July), second bent Al strip, white blocks, extra bars.
7. **Chamber material Al**, from the SiMon2 paper (arXiv:1506.02305: "aluminum vacuum chamber"). It was steel. The lower pipe stays steel: no source found.

## In the beam
- **Square object in the neck** (2, 7, 22 July, 10 August): pale, 33 +- 3 mm, rounded corners, central hole about 4 to 5 mm, at y -496 +- 15, centred within 2 mm. Not identified. Material (plastic) and thickness (3 mm) are guesses.
- **White cap on the window flange** on 9 and 14 July: diameter 125 mm, with a raised centre of 69 mm. Drawn 9 to 15 July. Heights (10 + 10 mm) are guesses. It was therefore in the beam during the B4C night.
- **Green cap** ends on 1 July: the photo of 2 July shows the neck open. The neck itself was there from June to 7 July and again from 22 July; it was off on 9, 10 and 14 July. The exact days in between are not known.
- **B4C target (14 July).** It stood on a rod, **284 +- 20 mm above the flange, y = -262 +- 25 mm**. The disc is 93 +- 8 mm across and its centre is about (-23, +22) +- 12 mm. Both old versions were wrong (y -530 in `target_b4c`, -468 in `pf_target_disc`). `ntof_b4c_target` assumed the capsule height, so this may change its solid angles. The orange-film and board holder is drawn; its material is a guess.
- **SiMon2 foil:** added as `pile_simon_foil` (1.5 um Mylar). The paper gives LiF converters of 10 to 400 ug/cm2 and does not say which was used, so the LiF is not in the part. Height and radius are guesses. Not seen in any photo.

## Beam axis (the lead's question)
- Four top views give the axis of the top flange at (-12.7, 1.2), (-7.0, 5.1), (-12.8, 2.7), (-14.4, 5.3). The mean is **(-12 +- 3, +4 +- 2) mm** (scatter), with 5 to 10 mm of pose systematics on top.
- The older floor-photo fit gave (1, -16) +- 7. The two disagree in both coordinates. **z = -16 is not confirmed.**
- (0, 0) is not clearly excluded, so pipe, flanges, window and stack are now on (0, 0), as asked. The pile pieces stay where the photos put them.
- The capsule is at (-12, -6). The top views and the capsule both favour x = -12. The alternative is to move the whole beam line, FLUKA collimator included, to about (-12, 0). This is the lead's or Dylan's decision.

## Li-PE disc and the floor
- Measured: radius 600 mm, top 65 +- 8 mm above the floor, a gap of a few mm all round, four sectors. The bottom is not seen.
- **22 cm is better supported**: the 2026 n_TOF table (120 x 22 cm), a 2025 paper (20 cm), the 2026 FLUKA (23 cm). Against it: Weiss 2015 and the ADD-2 drawing (10 cm, 65 mm of it below the floor) and one label of March 2026 (11 cm). Two layers of 11 cm would explain both, but no source says so.
- With 22 cm the disc spans y -1665 to -1445. It then sits 12 mm above the FLUKA plate (top -1677). With 11 cm the collimator would have to be about 120 mm higher.
- Drawn as two halves of 110 mm; the upper one has a 70 mm slot for the lower hose. The split is only for drawing.

## Lead stack in the pipe
- Not visible in any photo. Renamed "ASSUMED ... (never seen)", confidence `guess`, with an odd colour.
- Weiss 2015: lead discs after the collimator are the default, length "adjusted to the needs". ADD-2: 450 mm. 2026 tables: 50 cm.
- The seven loose rings have the size of such blocks (163 mm, bore 44), so some blocks may have been taken out. 96 kg depend on this.

## Mass of the pile (kg; old model in brackets)
| | before 4 August | after |
|---|---|---|
| Brown-wrapped lead plates | 190 (209) | 191 (155) |
| Film-wrapped lead slabs A to D | 126 (149) | 0 (0) |
| Dark lead rings | 74 (74) | 74 (63) |
| Wrapped bricks and bars, taken as lead | 171 (209) | 179 (195) |
| **Lead, sum** | **561 (640)** | **444 (413)** |
| Borated PE | 105 (118) | 132 (123) |
| Li-PE disc, if 22 cm | 250 (115) | 250 (115) |
| Assumed stack in the pipe | 96 (96) | 96 (96) |

- Error on the lead sum: +-44 / +-33 kg if the size errors are independent, +-196 / +-137 kg if they are all in one direction. The thicknesses are read the same way everywhere, so the truth is in between. I would quote **560 +- 120 and 440 +- 90 kg** (my judgement).
- These errors do not include the assumption that the wrapped bricks are lead.
- The four film slabs left on 4 August. A, B and C are likely; for D the photos do not decide. They lay on all four sides (E, N, W, S), so the loss is roughly symmetric.
- The rise of borated PE after 4 August is partly the better view of the west side in August. It is not evidence that slabs were brought in.

## Uncertain
- The slab under brown plate SW in layer 2 is hidden and guessed. The south side in July rests on one June photo with a poor pose; plate SE differs by 75 mm between June and July, which can be the pose.
- Heights of the pipe foot and low flange: +-30 mm, not seen. The flange was raised 33 mm so that it carries the Li-PE ring.
- A plastic bag beside the crate is not drawn. Flange bolts, claw clamps and the valve below the floor are not drawn.

## For other roles
- **room:** `fluka_floor` has a hole of radius 500 mm. The disc needs about 610 mm, otherwise disc and floor overlap.
- **lead:** drop `target_b4c`. The collimator depth depends on 22 against 11 cm.
- **arms:** on 10 July (0710_154225069) a dark disc up to 64 mm across hangs on strings over the white cap. It is most likely the "Marex" target of the logbook. It is not in my parts.

## Questions only Dylan can answer
1. What is the 33 mm square with a hole in the window neck?
2. Were lead blocks inside the lower pipe, and how many?
3. What was the white cap on the flange from 9 to 14 July? Was it left on for the B4C runs on purpose?
4. Which four slabs left on 4 August?
