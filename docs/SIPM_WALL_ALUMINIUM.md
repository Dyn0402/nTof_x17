# The rear aluminium sheet of the SiPM walls: on in May, OFF in July 2026

**This page is the reference. The rear 2 mm aluminium sheet was not on any of the four SiPM walls during the July–August 2026 n_TOF
campaign, and it is not on them now.**

## What we know, and from whom

| statement | source |
|---|---|
| The aluminium was removed from the back of **all** walls. Only the black foils were left, on both sides. The sheet was not structural. | Riccardo Mucciola, e-mail to Dylan, 28 December 2026, in answer to "was the 2 mm sheet mounted in July?" |
| The walls were not modified after the dismounting. They are at CERN and easy to access. | the same exchange |
| In May 2026 the sheet was on the one wall that was used (behind Det-3 = chamber A). An Sr-90 test at the end of May showed that it stops electrons of 1–2 MeV, and the plan was to remove it or to replace it with foil. | May logbook and status document |
| Size: 620 × 569 × 2 mm, 0.54 g/cm² ("piastra2" in the CAD, `plate_out` in our tables). | CAD |

**Not known:** the exact day of the removal (between the end of May and the July installation).
**Not covered by the e-mail, so we keep it in the model:** the front plate ("piastra1", `plate_in`), which is only a frame around a large window,
and the small plates that carry the SiPM boards.

Some notes say "about 1 mm" or "1.7 mm" for this sheet. Both are wrong. The 1.7 mm was an error of our CAD conversion, corrected on 24 December 2026.

## Do not confuse it with other aluminium

| piece | when | where |
|---|---|---|
| **rear sheet of the SiPM wall** (this page) | on in May, off in July–August | between the bars and the plastic scintillators |
| 2 mm plate on Micromegas detector 4 | from 12 May | on the chamber, a γ-flash test |
| aluminium behind Micromegas detector 3 | about 13 to 15 May | between the chamber and the wall |
| 2 mm front frame of the wall | always | in front of the bars, with a large window |

## Which of our simulations have the sheet (wrong for July)

Every Geant4 sample made with `--mechanics data/geometry/ntof_mechanics_g4.csv` before 28 December 2026 has the four sheets. Among them are:

- the neutron library `neutrons_thermal_ear2_g3163d6b` (24 December);
- the ¹²B samples `b12_cfrp_ear2_g3163d6b_m2` and `b12_cfrp_ear2_pose1225`, and everything built on them (`rerun/ntof/holistic*`);
- the Geant4 side of the wall and plastic closure (`scint_cal`).

Samples without `--mechanics` never had the sheet. They also lack the rest of the frame.

The table without the sheets is now the standard file in MX17_Full_Geant. The old one is kept as `ntof_mechanics_g4_with_rear_sheet.csv`, for May only.
**Trap:** the room table of `ear2_room` contains the same sheets again (`wall_al_6_A`, `wall_al_6_B`, `wall_al_6_C`, `wall_al_7_D`). They are now
dropped in `ear2_room/edits.json`. A run with the room and a table made before that has them back.

## What changes in the results

New Geant4 samples without the sheet, 28 December 2026 (`rerun/ntof/holistic3/report.html`, roles `xs`, `fastdata`, `second` and `room`).

**2026-12-30:** with the corrected beam the ¹²B yields are 1.24 (0.93–1.64) for the ³He capsule and 1.08 for the B4C disc (`rerun/ntof/holistic7`). The table keeps the values of 28 December. The early hard pulses
of 3–7 MeV with ³He are now 2.19 times Geant4 with the corrected plastic scale, and about 2.4 when the fibre and the new beam place are scaled in.

| quantity | with the sheet | without the sheet |
|---|---|---|
| ¹²B wall + plastic triggers per decay (hardware thresholds, drawn capsule) | 1 | 1.30-1.31 (the first estimate of 1.24 was for pairs above 2.5 MeV) |
| ¹²B yield, data over prediction, capsule as drawn (6.8 g of fibre) | 1.97 (1.56-2.48) | 1.42 (1.14-1.77) |
| ¹²B yield, measured capsule shape, published liner (12 g) | 1.29 (0.99-1.69) | **0.91 (0.70-1.20)** |
| ¹²B yield, measured capsule shape, drawn liner (17 g) | 0.97 (0.76-1.24) | 0.67 (0.53-0.86) |
| ¹²B yield, B4C disc of 14-15 July | 1.54 (1.15-2.02) | **1.05 (0.77-1.40)** |
| second tracks, data over simulation, published capsule | 1.20 ± 0.08 | 1.09 ± 0.07 |
| second tracks, data over simulation, drawn capsule | 1.26 ± 0.07 | 1.13 ± 0.07 |
| late ¹²B: plastic pulses of 3-9 MeV with a wall pulse (data 0.630 ± 0.012; 0.574 until 29 December, time window too narrow) | 0.549 | 0.683 at an outside share of 15.4 %; Geant4 range 0.66–0.71, a wall loss of 0–4 % is possible (`rerun/ntof/holistic4/`) |
| early captures (1–20 ms, ³He): share of plastic pulses above 3 MeV with a wall pulse, data over Geant4 | 2.45 ± 0.26 | **0.87 ± 0.05** |
| early captures (1–20 ms, ³He): plastic pulses of 3–7 MeV, data over Geant4 | 2.17 ± 0.19 | 2.29 ± 0.20: a stated limit |
| early captures (1–20 ms, ³He): triggers, data over Geant4 | 5.1 ± 0.6 | 1.97 ± 0.17, from the missing plastic pulses |
| capture triggers per 10⁷ neutrons, old cascade (`rerun/ntof/pass2/AUDIT_PLAN_2026-12-16.md`; all the mechanics, not the sheet alone) | 147 ± 4 | 211 without any mechanics |

The ¹²B rows without the sheet carry the share of triggers from ¹²B made outside the capsule as an error (15-26 %).

The reconstruction of the tracks does not use the sheet. Positions, angles, the ¹²B half-life and all numbers that come from data only do not change.

## Can we see it in the data?

In part. A wall pulse is followed by a pulse in the scintillator behind it 0.53 to 0.60 times as often in May as in July. Geant4 predicts 0.66 to
0.86 for the sheet alone. The May scintillator was a different one, so this supports the removal but does not prove it: `rerun/ntof/wall_sheet/report.html`.

## LNL

The walls come to LNL without the sheet, so nothing has to be asked or removed. The energy sum with the 5 cm plates is then the case that was called
`flatNP`: a width of 1.9 MeV (5 in PMTs) or 2.4 MeV (2 in PMTs) at 17.6 MeV, and an X17 peak at 15.7 MeV instead of 14.1 MeV
(`lnl_x17/energy_resolution/ESUM_RESOLUTION.md` §7.4). The black foils must stay, because they keep the light out.
