# Role `bins`: spill trays and the aluminium structure

Files: `changes.json` (written by `mkch.py`, `br.py`), 17 photo poses in `../poses/bins.json`, comparison pictures in `img/`.
Frame: +y up, +x north, +z east, mm. Heights are quoted with the base profiles' top at y = -815.

## The lead must do this
1. Remove the entry `frame_long_E` from `set` in `edits.json`. It is applied last and puts the beam back at y = -881, 43 mm too low. It then cuts into `bin_ledge_SE/NE`.
2. `pile/changes.json` drops `pf_lipe_disc` and `physics/changes.json` sets it. The build stops when both files are given. I built with arms, room, cables, pile and bins, without physics.

## Is there a tray under arm B? No.
- 0810_071929667 sees the space under B. A tray there would cover u 233-870, v 1253-1560. The part that is not hidden (u 640-870) shows cables, base profile B and the pile.
- 0717_090049294 shows only the trays of C and A.
- 0810_091300525, after dismantling, shows three tubs and three grates.
- "Four on 17 July" in `research/PHOTOS_ROOM.md` section 4 is wrong. The logbook speaks of trays for the arms; no photo shows a fourth.

## Trays
- Product: RS PRO 893-0369, 20 l, 600 x 400 x 155 mm, PE, 3 kg (sg.rs-online.com, tanks-direct.co.uk). It matches: the hole grid fits 45 holes with pitch 101.5 +-0.4 and 40.3 +-0.2 mm, and the tray is marked 20 l. The maker's page was matched by size and look, not by a part number on the tray.
- Drawn hollow: rim, ledge, four walls (in four steps), bottom, grate with 5 x 9 holes and two end cut-outs. Wall of 3 to 3.5 mm and the 1.5 / 1.5 kg split are assumptions. The drawn tray weighs 3.06 kg.
- Places on 10 August (rim centre x, y, z; yaw; tilt with the outer side higher):

| tray | fit | drawn | stands on |
|---|---|---|---|
| A | 7, -620, 487 (+-5); 9.2; 4.1 +-0.4 deg | 2, -615, 493; 9.2; 4.4 | `frame_low_A` and `bin_support_A` |
| C | -33, -643, -504 (+-6); -9.0; 1.0 +-0.5 | -33, -635, -504; -9; 2.35 | `frame_low_C` and `bin_support_C` |
| D | 453, -636, -6 (+-6); 0.1; 6.5 +-0.4 | 461, -633, 1; 0; 7.1 | base profile D and `bin_support_D` |

  The drawn places differ from the fits by up to 8 mm. They were moved so that the trays stand on their supports and do not cut each other or the posts. Tray D keeps a gap of 7 mm over base profile D.
- The inventory's estimate for A (580 x 380, y -620 to -770) agrees: the grate is 575 x 378 and the tray reaches from -615 to about -770.
- Dates. A and D from 13 July (logbook), with an early place until 14 July (0714_142722875). C from 15 July: the logbook has the last cells on 14 July, and 0714_180729209 (18:07 UTC) shows only one tray. This is an inference.
- The trays were moved. On 17 July (0717_090012749) A stood about 30 mm further out and C roughly 100 to 230 mm further north. The place of 10 August is drawn from 15 July on.

## Frame: what was wrong
- The long beams E and W were 90 mm high. They are single 45 x 45 profiles. The west beam was 80 mm too close to the beam axis. It is two pieces with a gap at the west column (0702_WA0003). A short middle piece joins them.
- Posts are 1200 mm (fit 1201 +-6), not 1222.
- Base profiles B and D are 45 x 45 and run between the two beams.
- Six new profiles: `bin_support_A/C/D`, `bin_cross_C/D`, `bin_beam_W_*`. Two ledge blocks carry the east beam at the columns.
- **Corner brackets DA and BC had only one of their two legs.** The CAD has them as two pieces 0.1 mm apart and the build script kept the larger one. With both legs the CAD mass gives 2.77 g/cm3, before it gave 5.2. All eight were cut back where they entered the chamber support plates (up to 8 mm).
- `frame_low_D` ends on 14 July. This is inferred: tray D stands about 25 mm too low for it. No photo shows it being taken out.

## Holders: what was wrong
- `hold_u_2` is 800 mm long, as the arms role also found. With `hold_v_1` that makes 8 x 800 mm, the number in offer OC26-0450. Four 600 mm bars per arm are in the offer; I find two per arm.
- The 60 mm blocks `hold_s_*` are uprights of 150 mm (152 +-6): now `bin_stub_*`.
- Upper bars at y = 268 (were 285 and 261). `hold_u_1` is 30 mm further in.
- `hold_v_1` stands against the inner face of the outward bars (lateral 287) and reaches y = 508. Its outward place differs per arm: A 490 +-9, B 540 +-15, C 507 +-10. Drawn at 483, 526, 525, 484. C is 18 mm off its photo value so that it clears the cell clamps.
- **Before 15 July** (0714_142722875, 0714_142718378, 0714_142726690, measured on arm A only): the uprights stood at the outer end of the lower bars (517), `u_2` on their inner face (487, y -205), `u_3` at 517, `u_1` at 441. These are the `bin_early_*` parts; the final ones start on 15 July. B, C and D are assumed equal to A. The early vertical bar of arm B is left out (0.72 kg), because it would cut the clamps there and its place is not seen.

## Profiles as material
Full squares with an effective density: 30 x 30 at 0.9 kg/m (1.0 g/cm3), 45 x 45 at 1.6 kg/m (0.79 g/cm3, Rexroth 45 x 45 L; maker not known, +-20 %), 20 x 20 at 0.45 kg/m (a guess). Gussets and feet are not drawn and their mass is missing.

## Contradictions, not averaged
- In my fit the cells and holders sit 14 +-8 mm lower against the frame than in the model. The arms role finds 8 +-6 mm. I left the holders tied to the cells and the frame to the photos.
- The early paddles stood on `u_2`, so they were at about 480 outward and 38 mm lower than in `arms/changes.json` (462, y = 0).

## Overlap test (own parts against all others; sampling, not exact)
None among my own parts. Left, all with parts of other roles:
- arms: `ls_bottle_A` cuts `hold_w_2_A` by 17 mm in height and 20 mm in x (26 cm3); `ls_bottle_D` cuts `hold_w_2_D` by 2 mm. Their bottles are uncertain by about 12 mm.
- cables: `cab_hv_A2` goes through the early tray D; `cab_gas_in`, `cab_sig_A`, `cab_sig_D` touch the early vertical bars (each about 1 cm3 or less).

## Weak points
- `bin_cross_C`: only 200 mm seen, in one photo. Its length is a guess.
- `bin_cross_D`: the west part is not seen. `bin_support_D`: length inferred, seen on 14 July only.
- What carried the outer side of the early tray A, and the outer ends of the west beam, is not seen.
- Early tray D: 40 mm.
- Holders of B and C: only the vertical bar was measured there; the rest is arm A's.

## Questions for Dylan
1. Was the lower frame bar on side D taken out when the tray went in?
2. Were the trays shifted on purpose in July (C by 100 to 230 mm)?
