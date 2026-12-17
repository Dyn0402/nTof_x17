# What the new detector information changes in the analysis (synthesis of 2026-12-16)

Between 14 and 16 December we learned what the readout board, the insulator, the mesh, the resistive strips, the sheet
resistance and the field cage really are. This page puts these facts together and says what to rerun, what to
investigate again, and what to leave alone. The ledger `CHANGES_2026-12-14.md` stays the folder-by-folder list for the board, the insulator
and the mesh. This page adds the facts of 15 and 16 December, which the ledger covers only in part.

**Audited 2026-12-17 against `DECISIONS_LEDGER_2026-12-17.md`.** This page is a plan, not a source of truth. Where it
and the ledger disagree, the ledger wins.

This is a synthesis. The only new calculations are four short scripts in `rework_2026-12-16/`, with their output next to them.
No analysis was rerun.

## Answer

1. **No data has to be reconstructed again.** The reconstruction reads none of the changed numbers. The bench and SPS
   pass 1 and the n_TOF pass 2 stand.
2. **One closed study should be reopened: the X neighbor asymmetry.** We excluded the resistive strips in October
   because we believed their pitch was 761 or 800 µm. The pitch is 780 µm, equal to the pad pitch. That was the one
   case in which the study said the strips could be the cause.
3. **One constant in the simulations is wrong by a factor 1.3 to 2.3 (chambers A to D).** The charge spreads along the resistive strips
   more slowly than the simulations assume. This affects the response kernels and the γ-flash accounting. It removes most
   of an unexplained discrepancy in the gain recovery after the flash.
4. **The Geant4 samples behind the n_TOF comparisons have to be produced again, once.** The geometry header has to be
   completed first, since it still has the old strips and foils.
5. **The field cage gives a testable explanation of the edge bias.** The existing edge data already separate the chambers according to
   their resistor chain.

## 1. The facts, and how well we know them

| part | before | now | how well known |
|---|---|---|---|
| readout board | 1.70 mm | 0.53 mm, 0.50 mm in the active area | production sheet (Bertrand Mehl). Nothing fills the rest of the CAD's 1.70 mm slot: only the 5 mm Rohacell, glued directly under the board (Dylan, 2026-12-17) |
| insulator under the strips | 70.5 µm effective | 53 µm (44 to 58) | production sheet. The range comes from the resin flow and the permittivity |
| mesh | three different models | Asada MS-400/19, calendered to 23 µm, 0.0071 g/cm²; stainless steel of unknown grade; tension about 12 N/cm | type decided by Dylan (2026-12-14). The grade is not known. Stephan's notebook gives 9 to 15 N/cm on single boards |
| resistive strips | 550 on 800 µm (or 100 on 488) | 486 ± 5 on 780 ± 3 µm | microscope, two June boards. A, B and E show no 683 µm beat. **Adopted for A–E by Dylan on 2026-12-16**, without waiting for Stephan |
| sheet resistance | 1.1 to 2.0 MΩ/□ from the old charge-spread fit | **no value decided.** Stephan: about 3 MΩ/□, ± 40–50 %. Our derivations: 4.0 ± 0.7 (probe readings converted) and 3.6 ± 0.7 (charge spread, five chambers) | the two derivations agree (difference 0.4 ± 1.0). `sheet_resistance_2026-12-16/README.md` proposes 3.7 ± 0.5 (3.8 before 12-17); Dylan has not adopted it. The old band is retired |
| field cage | unknown | three 5 mm rings; three resistors on A, C, D, two on E, none on B | CAD and measured currents. The missing link on E is not known |
| pillars | 0.6 mm | **0.6 mm, the mask taken at face value** (decided by Dylan, 2026-12-16). Pillars can come out larger than the mask | the microscope (June bulk) shows 0.69 to 1.05 mm across, depending on the edge. That is a stated limit, not the model |
| foils | window Al 0.1 µm, back foil 25 µm | window 60 µm and back foil 60 µm, each with 0.2 µm Al on the side away from the chamber | Stephan, relayed by Dylan on 16 December |

## 2. Reinvestigate

### 2.1 The X neighbor asymmetry (first priority)

**Done 2026-12-16: `rerun/paper1_gap/xasym_registration/README.md`.** One phase explains A and B, and probably E. Copper is excluded. The size is still open.

**What we see.** On the June boards, the two neighbors of the central X strip do not receive the same charge. The
difference varies smoothly over the board, has both signs, and is absent in Y and on the boards built before June. We closed the
study on 23 October without a cause.

**Why the closure no longer holds.** The study (`MX17_Geant/scratchpad/2026-10-21/FOLLOWUP.md` §15) excluded the print of the resistive strips
because strips on another pitch than the pads average out within about 30 mm. It added that "only a production pitch
of exactly 780 µm would reopen registration". Four facts now point the same way:

- The June print is on 780 ± 3 µm, and the January to May print is on 683 µm. The asymmetry exists on the June boards and not on the earlier ones.
- On 30 November, before the photos, `rerun/paper1_gap/sharing` fitted the sharing and the asymmetry of chambers A, B and E
  with one registration phase per board. The fit needs a pitch within 0.07 to 0.22 % of the pads.
- The missing beat, which the study read as "the simulation overstates the strips 5 to 10 times", is what a 780 µm
  print predicts. This conclusion of the study also falls.
- A static model with the measured 486/780 print gives modulations of the observed size (table), if the charge that arrives over a
  gap goes to the nearest strip. If that charge stays where it lands, the asymmetry comes out 4 to 6 times too small.

| chamber | sharing amplitude: measured | model | asymmetry amplitude: measured | model |
|---|---|---|---|---|
| A | 0.113 ± 0.012 | 0.17 | 0.100 ± 0.041 | 0.06 |
| B | 0.185 ± 0.031 | 0.16 | 0.091 ± 0.031 | 0.06 |
| E | 0.195 ± 0.019 | 0.27 | 0.217 ± 0.033 | 0.26 |

(`rework_2026-12-16/strip_registration.py`. The cloud width is set from the mean sharing, and the print has no free parameter.)

**What speaks against it.** Two points have to be answered before we claim a cause.
- The audit of October found on chamber B that the sharing does not follow the asymmetry. The November fit finds that it does, but with
  only 441 tracks on B.
- The fits need the strip offset to change by about 390 µm across chamber A and 860 µm across chamber E. The photos show the gap
  within 25 µm of the pad center at all three places where we can see it, on two boards. This can be chance, or the photos may have been taken near the place
  where the print was aligned.

**What to do.** Fit one phase per board to the raw October survey, which is still on the desktop (`~/x17/nb_asym_raw`), for all
five chambers and the May board. Then run the full response simulation at 486/780 µm at a few fixed offsets. The test passes if one phase reproduces
both the sharing and the asymmetry on chamber B, and if the May board stays flat.

**What it would change.** Paper I could state a cause in place of "leading hypothesis, unproven". The same map explains why the X
velocity varies across chamber A. It does not require a new pass: the position effect is at most 44 µm (A) and
116 µm (B) per cell, and the angle effect is 0.05° on average.

### 2.2 The spreading constant D, and what was built on it

The simulations and the γ-flash accounting use D = 1.0 m²/s (2 MΩ/□ on the old insulator), described as "fixed by the data".
It came from the time constants of the retired copy kernel. Pass 1 measures the spreading directly on the Y view:

| | simulations | A | B | C | D |
|---|---|---|---|---|---|
| spreading constant (m²/s) | 0.88 | 0.38 | 0.51 | 0.46 | 0.68 |
| drain time of the strips (ms) | 17 | 41 | 30 | 34 | 23 |

(`rework_2026-12-16/diffusivity_and_drain.py`. The first row compares the same effective constant on both sides.)

**γ-flash recovery.** The gain study found that a 17 ms drain without an offset is rejected, and that 58 ± 17 ms fits chamber A. We refitted
its table with the measured drain times (`flash_recovery_tau.py`). On chamber A, χ² goes from 54.8 to 12.2 for 7 degrees of freedom
without any offset. On chamber C it goes from 53.5 to 20.3, which is better but still not a good fit. The deficit at t = 0 is then 5.7 ± 0.3 % on A, above
the 3.5 % (2.9 to 3.8) predicted with the new insulator. The time constant is therefore mostly explained, and the size is not.

**What to do.**
- Change the held value of D in `ntof_processing/mm_flash/insulator.py` to the value of each chamber, rerun `production_insulator.py` and the
  recovery fits, and correct `ntof_gamma_flash/README.md`. These say that the drain time "stays at 17 ms".
- Correct the statement in the ledger that the production kernels change amplitudes by about 3 % "at the same diffusivity". The comparison is valid, but
  that diffusivity is not the measured one.
- Chamber E is resolved (`sheet_resistance_2026-12-16/README.md`): the joint bench fit gives 0.26, which agrees with the beam (0.22).

### 2.3 The edge bias and the field cage

**Done 2026-12-16: `FIELD_CAGE.md` section 6.** The sign on A and C comes out only if the bare FR4 is charged. The missing link of E is not identified.

The table gives the X angle bias near the two x sides on the bench, with + meaning that charge is pushed inwards
(`edge_bias_by_chain.py`, median of fitted minus reference tangent).

| chamber | chain | low x, 5–10 / 10–15 mm | high x, 5–10 / 10–15 mm |
|---|---|---|---|
| A | 3 resistors | +0.13 / +0.10 | +0.12 / +0.10 |
| C | 3 resistors | +0.10 / +0.02 | +0.11 / +0.06 |
| E | 2 resistors | −0.06 / −0.02 | 0.00 / +0.01 |
| B | none | −0.17 / −0.22 | +0.31 / +0.23 |

Chambers A and C are pushed inwards on both sides, which is the sign that `FIELD_CAGE.md` derives for three resistors. Chamber E does not show
the inward bias, and the note predicted a weaker or opposite bias for it. Chamber B has the largest bias, and it is not symmetric, which is
plausible for floating rings. Chamber D is left out, since its X readout is faulty at low x. We have no errors on these medians yet, and each has 33 to 133 tracks.

**What to do.** Solve the potential of the wall in two dimensions for the three cases (three resistors, two resistors for each possible missing link,
floating rings) and drift electrons through it. This can tell which link is missing on E. The result stays outside our fiducial region, since the
bias is gone 30 mm from the side.

**One sentence to correct.** The technical report (T7) says that the bias has opposite signs on the two sides for "chambers A, C and E". The
table supports this for A and C, not for E.

## 3. Rerun

### 3.1 The n_TOF chain (independent of everything above)

**Not now (Dylan, 2026-12-17 afternoon): "for today I only want to run simulations analysis on things that will
affect Paper I. DO NOT START ON N_TOF ANALYSIS. We need to finish Paper I first."** Stage 3 of pass 2 is the next n_TOF
step when that work resumes. The plan is `rerun/ntof/pass2/AUDIT_PLAN_2026-12-16.md`.

### 3.2 One new Geant4 production

The old samples stop too many soft electrons. At 2 MeV, 13 % of electrons reach the wall behind the old board and 33 % behind the new
one. Behind the chamber, the old board scatters 1.4 to 1.5 times too much. This touches the digitised n_TOF events, the pair response, the same-chamber comparison, the energy
response below 4 MeV, the plastic and wall comparison, the wall-pointing explanation, and the share of the γ-flash charge that is born in the board.

**Complete the header first** (`MX17_Geant/shared/MX17ModuleGeometry.hh`), so that we produce the samples only once:

**Done 2026-12-16/17 (MX17_Geant `3cb5bb8`, `7d345c6`, the replica fix `3d82172` and the pillar fix `dd2d556`).** The header now has every row of the table below.

| item | was in the header | now in the header (`7d345c6`; pillars `dd2d556`) |
|---|---|---|
| resistive strips | 550 on 800 µm, coverage 0.6875 | 486 on 780 µm, coverage 0.623, gaps over the pad centers (`3cb5bb8`) |
| back foil | 25 µm Mylar, 0.1 µm Al | 60 µm, 0.2 µm, Al facing away from the chamber |
| window Al | 0.1 µm, on the drift side | 0.2 µm, on the outer side |
| pillars | 0.6 mm | 0.6 mm, the mask taken at face value (Dylan, 2026-12-16). The photos show 0.69 to 1.05 mm, which is a stated limit. (`7d345c6` built 0.88 mm by mistake; `dd2d556` corrects it.) |
| field-cage rings | plain FR4 | three 17 µm copper rings, 5 mm wide at 5–10, 15–20 and 25–30 mm above the mesh, set into the gas side of each 1.62 mm board. The copper is the same on all five chambers, since they differ only in the resistor chain |

The lxplus copies are pulled and rebuilt (`CHANGES_2026-12-14.md`). A test cluster sizes the new library; the
production sizing is in `MX17_Geant/HANDOFF.md`. The library settings are decided (Dylan, 2026-12-17; section 5,
decision 3): 5 billion neutrons, the measured drift gap of each chamber, the best estimate of the gas pressure,
Ar/iso 90/10 and the chamber distance of decision 1. **The production is not started now: Paper I comes first.** New X17 signal samples also need the
lifetime of 4.9 ps with the prompt case next to it. The old `nose` library cannot be repaired, since its chambers are 5 mm too close.

### 3.3 The response kernels

New kernels should have the 486/780 print, the 53 µm insulator and the spreading constant of each chamber. Because the strips and the pads have
the same pitch, the box shrinks from 31.2 mm to one pitch, but the print offset becomes a parameter that has to be scanned. Do this for section 2.1 first. Repeat the older
simulation comparisons (T13, T14, `hv_slope`) only if Paper II quotes them. The slower spreading raises the Y amplitude, but we have not computed whether this closes
their amplitude deficit of a factor 1.7 to 1.9.

**Checked 2026-12-16/17: which older simulation comparisons the papers quote.** We searched Paper IIa (`papers/paper2`), Paper IIb
(`papers/tpc_mixing_review`), Paper I v5 and the technical report for the study names and for their numbers.
- T13 (wft on simulated waveforms), T14 (simulated against measured waveforms: amplitude ×0.53–0.64, f_eff 0.1–0.25) and `hv_slope`
  (Garfield gain slope 0.296 against 0.449 per 10 V) are not quoted. The gain slope in Paper I v5 (doubling every 17.5 V) and in the
  technical report (current doubling every 13.3 V) are data. **Not repeated.**
- The `fc_headon` arms are quoted indirectly: Paper IIa §4 gives σ0 = 0.30 mm "from the beam measurement at normal incidence", which
  is FC item 5. We reran the SPS arms with the 486 µm box (condor 4883146). The box moves σ0 by 0 to +0.007 mm, so the paper text needs
  no change for the geometry. The rerun on today's code gives 0.31–0.34 mm at either box width, because the reference fit chooses
  another t0 sample on about half of the head-on tracks. That is a reproducibility question of the FC measurement, not of the strips:
  `rerun/model_audit/followups/fc_sigma0_trade/REPORT.md`, addendum 2026-12-16/17.
- The coupling report's imaging route (Paper II hits_daq) was recomputed with the as-built kernels:
  `papers/paper2/hits_daq/report_coupling/report.html` §4.

## 4. Leave alone

- **Bench and SPS pass 1, n_TOF pass 2, and every resolution, efficiency and gas result of Paper I.** They come from data.
- **The shared footprint σ0 = 0.30 mm.** It is fitted on beam data. Its explanation changes slightly (a strip of 486 µm in place of 550 µm).
- **The X width excess.** The strip print adds a constant width and the excess grows with drift depth, so we do not expect the print to explain it.
- **The Garfield field maps and the mesh transparency.** They use a slightly different weave. Nothing we quote needs them now.
- **The board-bow model.** It waits for the mounting and the overpressure, which the data do not give.
- **The wall undershoot and the SiPM ageing.** Both are closed for the analysis: the trigger bias is at most 5 %, and 30 of the 32 SiPMs are stable within 3.4 %.

## 5. Order of work

**Decisions for Dylan**
1. ~~Chamber distance~~ **Decided 2026-12-17 afternoon for the simulation: 239.6 mm (A, C) and 239.1 mm (B, D)**
   ("Do the chamber distance that the analysis suggests and gives us the best data-driven & consistent results. Ask me
   if there's a conflict."). The n_TOF analysis frame (234.6 / 234.1 mm) moves when the n_TOF work resumes, not now.
2. Delete four superseded stage-3 directories on ucla (132 GB) to make room. The audit suggests yes. It blocks stage 3.
3. ~~One new Geant4 library~~ **Decided 2026-12-17:** 5 billion neutrons (10:47: "Sure let's do 5 billion
   neturons"); in the afternoon the settings: the measured drift gap of each chamber (Dylan worries the gap may differ
   mounted vertically at n_TOF against horizontally on the bench: recheck later), the best estimate of the gas
   pressure, Ar/iso 90/10. **Not started now: Paper I first.**
4. Reopen the X asymmetry. We suggest yes.

**Questions for Stephan**
1. ~~Was a new screen, 486 µm on 780 µm, used on 8 to 10 June?~~ Settled by Dylan on 2026-12-16: 486 on 780 µm is the value for A–E. The question stays open for the record only.
2. ~~What fills the 1.70 mm slot under the board in the CAD?~~ **Settled by Dylan, 2026-12-17 afternoon:** nothing;
   only the 5 mm Rohacell is glued directly under the board. The Geant4 board (0.53 mm directly on the Rohacell)
   stands. The pad vias are not filled and the 5 mm window gap is flushed (same message).

**Steps**

| # | step | waits for |
|---|---|---|
| 1 | n_TOF stage 3 of pass 2, then the downstream analyses | **not now (Paper I first)**; then decision 2 |
| 2 | Asymmetry: one phase per board on the October survey | decision 4 |
| 3 | Correct D in the γ-flash accounting and redo the recovery fits | nothing |
| 4 | Complete the Geant4 header, rebuild on lxplus, test cluster (**done 2026-12-17**: header `7d345c6` + replica fix `3d82172`; the first test cluster 4883147 found the bug, the sizing test is 4883152) | nothing (question 2 settled) |
| 5 | Geant4 production, digitisation, and the comparisons of section 3.2 | **not now (Paper I first)**; settings decided (decision 3) |
| 6 | Kernels at 486/780 µm, and the asymmetry in the full simulation | step 2 |
| 7 | Field-cage potential and the edge bias | nothing |
| 8 | Paper text: strips (done 2026-12-16, `RESISTIVE_STRIPS_REWRITE.md`), sheet resistance, asymmetry, the sentence on chamber E | steps 2 and 7 |

## 6. What this page does not establish

- That the strip print causes the asymmetry. The evidence is strong, but the decisive test is step 2 and the photos are in tension with it.
- Which sheet resistance is right, and which value the papers quote. Dylan has not chosen one. The probe (4.0 ± 0.7) and the charge spread with chamber E (3.6 ± 0.7) agree; the drain times above use the older fit without E (2.9). With the probe value the drain would be 44 ms. Both are slower than the 17 ms of the simulations.
- The size of the Geant4 changes in the n_TOF results. We know the direction, and for some of them an estimate (`MX17_Geant/reports/board_2026-12-14/REPORT.md`).
