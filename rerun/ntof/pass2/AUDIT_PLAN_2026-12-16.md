# n_TOF pass 2: audit of 2026-12-16 and the next steps

We checked two things: whether the pass-2 reconstruction is complete and correct, and whether any of it used the
detector description that changed on 2026-12-14 (`docs/detector_spec/CHANGES_2026-12-14.md`). Then we list what to do next.

## Answer

- **The reconstruction of A, C and D is complete, and nothing in it depends on the board, the insulator or the mesh.**
  Nothing has to be reconstructed again.
- **The Geant4 comparison does depend on the board.** The event sample that we digitise keeps only tracks that reach the
  wall, and the old board stops too many soft electrons. This corrects the ledger and CAMPAIGN.md section 10.
- **Stage 3 of pass 2 has not been built.** Every analysis still reads pass 1.

## 1. Pass 2 is complete

| check | result |
|---|---|
| files on EOS `Analysis_pass2/stage2` | 47,243 = 4 × 11,811 − 1 (the one split table that is known not to exist); none empty |
| tables against the registry | 3,937 rows × A, C, D: every one found, no duplicate, none partial |
| code and recipe in every sidecar | A, C on `6561d588` with the A/C recipe; D on `9aef4870` without `floor30`; no diagnostic override |
| drift velocity and kernel values | identical to pass 1 on all 11,811 |

**A and C have fewer events than pass 1, and this is expected.** On production rows A has 27 % fewer events and C 21 %
fewer. Cosmic rows change by 0.5 % or less, and D by +0.1 %. The ringing correction removes early fits. We checked this
on run_145 stat090_0000: among events with a gated pass-1 track, pass 2 loses none after 20 ms, in A, C and D. Between
16 and 20 ms it loses 6 of 590 in A and none in C or D.

**Trial of stage 3 on the same sub-run:** it builds and passes the y guard. After 20 ms the number of gated tracks changes
by +3.5 % (A), +6.4 % (C) and +1.1 % (D). This is one sub-run of 543.

## 2. What the board change touches

| input | where its value comes from | affected? |
|---|---|---|
| footprint σ0 = 0.30 mm | fit to SPS beam data. `stackup_induction.py` uses the old 70.5 µm, but only to compare with the fit | no |
| `rc_D_y`, template, latency, kw, bow block | fitted to bench or n_TOF data | no |
| `rc_D_x` = 0, Dp, v, dead and hot lists | strip direction, gas, data | no |
| stage 3, v(t), κ, spline map | data, plus the chamber distance | not directly, see below |
| `steps_ear2_L19p5` and the digitised events | Geant4 with the 1.70 mm board and the placeholder mesh | **yes, through the wall selection** |
| `steps_nose`, `pairs_*_nose`, same-chamber data/Geant4 ratio | Geant4 with the legacy module | yes (and `nose` is being retired anyway) |

We searched the frozen code (`9aef4870`: `wft/`, `ntof_tracking/`, `common/`, `rerun/ntof/`) for the board, insulator
and mesh numbers and found none. The reconstruction code has not changed since then.

**The Geant4 sample.** `run_digi.py` selects tracks that cross the full gap *and* reach the wall, and sets the charge scale
on the same sample. The gas signal itself does not change. The sample does: at 2 MeV at the source, 13 % of electrons
reach the wall behind the old board and 33 % behind the new one (at 4 MeV 78 % and 82 %). In the present library, 28 % of
the wall-reaching tracks have less than 2 MeV in the gap. A new library will therefore hold more soft, strongly
scattered tracks. We have not computed how much this moves the pair response or the pose fits.

**The chamber distance.** The survey is of the entrance window, and the strips are behind 35 mm of CAD depth in front of the
board. The board thickness therefore does not enter, and the case for 239.6 / 239.1 mm stands. Two remarks:
- The thinner board bends more. The model gives 1.1 mm (0.5 to 1.6) at the centre for 3 mbar, where it gave 0.25 to
  0.44 mm. Two chambers bent by 1.1 mm change the A–C separation by 0.5 %. This is an uncertainty on the angle scale.
- The κ test in `MESH_DISTANCE.md` is weaker than it reads. It assumes a 30 mm gap. The gaps measured on the bench are
  28.4 mm (A) and 28.7 mm (C), and with those κ is closer to 1 at the *old* distance. The gap differs per mounting, so
  κ cannot decide. The case rests on the survey and the CAD.

## 3. Problems to solve before stage 3 is built

1. **The default arguments would take D from pass 1.** `ledger_canon.json` sends 2,358 D rows to `rerun_dbeam_L1` and 198
   to `side`, and both default to pass-1 directories. All three roots (`--stage2`, `--side`, `--rerun-dbeam`) must be
   the pass-2 `stage2`. With that, all 11,811 tables resolve. `reco_tree.py` has the same defaults.
2. **B has no pass-2 files.** The pass-2 tree needs links to the pass-1 B directories.
3. **The sidecar is wrong.** `ntof_stage3.py` writes "n_TOF pass 1" and code `ed0b1162` whatever it reads.
4. **The disk is too full.** ucla has 105 GB free (90 % used). The chain writes about 190 GB if the sizes are those of r2
   and r3.
5. **234.6 mm is typed into many scripts**, for example `capsule_tof`, `k_arm`, `source_imaging`, `same_chamber_physics` and
   `tracking_audit`. If only stage 3 moves to the new distance, they point with a wrong lever arm (2.5 mm at tan 0.5).
6. **The digitiser is not ready for pass 2.** It does not call `ntof_recipe.install`, `run_pass1.sh` does not set
   `X17_G4_W_MESH=35.1`, and the simulation bundle does not exist.

## 4. Plan

**Decisions for Dylan**
- **D1. Chamber distance.** ~~We suggest 239.6 mm (A, C) and 239.1 mm (B, D).~~ **Decided 2026-12-17 (Dylan): 239.6 /
  239.1 mm**, for the simulation now; the analysis frame moves at step 1 when the n_TOF work resumes. **Nothing in this
  plan runs now: Paper I first, no n_TOF analysis (Dylan, 2026-12-17).** **Hold lifted 2026-12-20 (Dylan) for steps 1 to 5; he asked
  to test both distances, so stage 3 is compared at 234.6 and 239.6 mm before one is chosen. Steps 6 to 8 still wait.**
- **D2. Disk.** **Done 2026-12-20 (Dylan):** the four views named here are deleted, with `stage3_r2_train` and `stage3_r3_vtmap`; ucla has 421 GB free. We suggested deleting `stage3_vtmap`, `stage3_vt_nomap`, `stage3_r2_vtmap` and `stage3_r2_final` in
  `$WORK_DATA/ntof_pass1` (132 GB). They can be rebuilt from stage 2. `stage3_vt` (the current analysis view),
  `stage3_r2_vt` and `stage3_r3_final` (the reference) stay. Scripts of the November studies still name the first four.
  **2026-12-22:** `stage3_r2` and `stage3_r2_vt` moved to EOS `july_beam/Analysis_pass1/retired_views_2026-12-22/` (checksums verified); fetch them back
  before `run_r3_chain.sh` or `gate_step3.py`.
- **D3. New Geant4 library.** **Decided 2026-12-17 (Dylan):** 5 × 10⁹ neutrons, the measured drift gap of each chamber,
  the best estimate of the gas pressure, Ar/iso 90/10. **Not started now (Paper I first).**

**Steps**

| # | step | needs | gate |
|---|---|---|---|
| 1 (done 12-20: `W_STRIP`, `$X17_W_STRIP`; trial sub-run identical) | One constant for the chamber distance in `geometry.py`, read by stage 3 and the live scripts. An override in code; the DAQ `run_config.json` files are not edited | D1 | with the constant at 234.6 the trial sub-run is unchanged |
| 2 (canon done 12-20: `ledger_canon_pass2.json`, all 15,748 tables resolve) | Pass-2 canon file, B links, correct sidecar; one script for stage 3 → v(t) → r3 chain → quality flags | – | every D row reads pass 2; sidecars name both codes |
| 3 (done 12-20: 543/543, y guard, no late loss; `gate_step3.py`) | Fetch `Analysis_pass2/stage2` (41 GB), build stage 3 (543 sub-runs) with `context_r2` | 1, 2, D2 | 543/543, y guard, gated tracks after 20 ms not below pass 1 in any run |
| 4 (done 12-20 at 234.6 and 239.6 mm: `distance/report.html`) | Refit κ, v(t) view, spline map on the new cosmic lines, flags `--low-charge r28 --b-box-cut` | 3 | held-out cosmic-line width not worse than r3; A's map checked on both sides of the 27 July access |
| 5 (done 12-21: EOS `Analysis_pass2/stage3`, analysis on pass 2, `before_after.html`) | Copy to EOS `Analysis_pass2/stage3`, switch the ledger and `paths.STAGE3`, then `PASS1_DOWNSTREAM.sh` (about 6 h) without its two Geant4 steps | 4 | before/after table; explain every number that moves by more than its error |
| 6 | Simulation bundle, `ntof_recipe.install` in the digitiser, muon closure | – (can start now) | median reco/true tangent 1.00 ± 0.005 per chamber and view |
| 7 | Pull and rebuild the lxplus Geant4 clones (still the old board), rewrite the job with `eosio`, test cluster, new EAR2 library | D3 | geometry dump shows 0.50 mm board and 0.0071 g/cm² mesh |
| 8 | Digitise the new library; redo pair response, pose fits and the same-chamber data/Geant4 ratio | 5, 6, 7 | also digitise the old library once, to measure what the board does |
| 9 | Write the results into CAMPAIGN.md section 8 and PASS1_DOWNSTREAM.md, close the lxops run | 5, 8 | |

Steps 6 and 7 do not wait for stage 3. The critical path is D1 → 1 → 3 → 4 → 5.

**Limitations to state, not to fix:** roadmap 4.8 is not in the pass-2 code (no stage-3 position or angle uses it); B stays on
pass 1 and has no angle; the chamber distance is from the survey and the CAD, not measured on the mesh.

## Status 2026-12-23

Dylan paused Paper I for the CNRS application and asked to push on with this analysis, using lxplus ("Go ahead with what you think is most
useful next, feel free to use our empty lxplus queue"). We take this as lifting the hold for steps 6 to 8.

- **Step 6 done.** Median reconstructed over true tangent, 800 simulated muons per chamber: A x 0.9953 ± 0.0024, A y 0.9995 ± 0.0024,
  C x 0.9990 ± 0.0016, C y 0.9987 ± 0.0014. All are inside 1.00 ± 0.005; A x is only just inside, and falls from 1.006 to 0.990 with
  angle. C x loses 6 % of the muons, near-normal ones at u = 10–30 mm, probably on its dead strips 208–261 (not proven).
- **Step 7 prepared, not submitted.** Options for drift gap per chamber and gas pressure are in MX17_Full_Geant `6040c32`. With the options off, the
  same seed gives the identical HitTree. With them on, no overlaps, mesh at 239.61 / 239.11 mm. The local build has the current header; lxplus needs a build.
  The header still has the old pillar grid. The digitiser reads only the drift gas, so we expect no effect on the digitised tracks.
- **Step 8 reference made (12-23 evening).** The old library `ear2_L19p5` is digitised with the pass-2 recipe: 9,837 (A) and 9,965 (C) events in
  `$WORK_DATA/ntof_pass2/g4_sim/`. Closure on these electrons: A 0.9987 / 0.9970, C 1.0011 / 0.9988 (x / y, ± 0.001). Response
  (`pair_response/`): P(≥ 1 track | 1 lepton) = 0.910 (A), 0.862 (C); P(≥ 2 | 2) = 0.66 ± 0.05 (A, 83 events), 0.51 ± 0.06 (C, 67 events);
  P(≥ 2 | 1) = 7.0 % (A), 0.5 % (C), of which within 40 mm (splits) 0.13 % (7) and 0.07 % (4). The far ones are most likely tracks of the overlaid
  data trigger, as in pass 1 (`PASS1_DOWNSTREAM.md`): A events without a lepton have a track 14 % of the time, C events 5 %. Pass 1 had P(≥ 1 | 1) =
  0.875 / 0.799 and P(≥ 2 | 2) = 0.476 / 0.425, but on the `nose` library, so this is not a like-for-like comparison.
- **Drift gaps re-measured 2026-12-23** (`gaps/report.html`, five-agent study in `gaps/team/`): the earlier in-situ gaps had a wrong-sign box correction. Final n_TOF gaps
  A 27.7, C 29.1, D 26.7 mm (n_TOF - bench -1.1, +0.2, -2.9; syst 0.6-1 mm); B not measurable at n_TOF (31.4 bench). D's cathode foil most likely sits closer to the mesh (inferred).
  **Decided (Dylan, 2026-12-23): the library uses these gaps**, order of `--drift-gaps` `26.7,31.4,27.7,29.1`.
- **Library test 4887233 done** (20 x 1e7, no failures, 56 min median, 0.9 GB): track counts agree between the gap sets within 2-5 %, energy in the gap scales with the gap. The lxplus copy of
  `reduce_gap_wall.py` had W_MESH = 30.1; set to 35.1 for this library (the test reduction used 30.1, which only affects u_mesh / v_mesh). **Production submitted 2026-12-23, cluster 4887327** (500 jobs, at most 250 at once, ~500 core-hours),
  output EOS `full_sim/neutrons_thermal_ear2_he055e49/`. Then `condor_submit stage2_prod.sub` in lxplus `~/condor/ntof/G4LIB1223/prod/` and the digitisation with the pass-2 recipe.
- **Steps 7 and 8, 2026-12-24.** Production 4887327: 500/500 jobs, 731 GB; reduction 4887463 (25/25), pair truth 4887480 (25/25), all clean. The step tables carry `in.root` in their `file` column; `run_digi._read_steps`
  takes the job name from the parquet name (use it for any reader of `steps_ear2_he055e49`). Digitised 30,000 of ~64,000 usable events per chamber (`g4_sim/g4_{A,C}_ear2_he055e49_pass2.parquet`).
  - Closure, reconstructed / true tangent: A 0.9989 / 0.9962, C 1.0009 / 0.9982 (x / y, ± 0.0005). All inside 1.00 ± 0.005.
  - Response: P(>= 1 | 1) = 0.888 (A), 0.849 (C); P(>= 2 | 2) = 0.55 ± 0.03 (A, 271 events), 0.46 ± 0.03 (C, 250); 0-7 % below 24 mm separation, 50-80 % above 40 mm.
  - Same-chamber correlated fraction, data / Geant4 = **0.20 ± 0.02 (A), 0.21 ± 0.02 (C)** (`pair_excess/pair_fold.py`; the angle cut on the Geant4 side was 0.6 until now, the data's is 0.5). Explained below.
  - **The factor of 5 is explained (2026-12-24, five agents + lead checks, `pair_deficit/report.html`).** The late data are ¹²B decays, not captures. On the capture part alone data / Geant4 = 1.0 ± 0.3, consistency only.
    Geant4's Al cascade is also wrong (7.72 MeV gamma in 66 % of captures, evaluated 21-27 %).
  - **Library g3163d6b complete (2026-12-25):** 500/500 jobs, 797 GB; extraction, pair truth and digitisation (30,000 per chamber, `g4_sim/g4_{A,C}_ear2_g3163d6b_pass2.parquet`) done.
    Closure A 0.9998 / 0.9977, C 1.0010 / 0.9987 (x / y, ± 0.0005). True pair fraction 2.78 ± 0.14 % at 0.5 MIP (old 3.74), 1.50 ± 0.16 % at the measured edges (old: no dependence).
    Capture pairs, data / prediction 1.1 ± 0.2 at 0.5 MIP and **2.4 ± 0.6 at the measured edges** (A and C). ¹²B pairs, data / prediction 1.4 ± 0.1 (A), 1.7 ± 0.2 (C). So the earlier "1.0 ± 0.3" for captures no longer holds.
  - **Pose fits done with a ¹²B source (2026-12-25):** capsule ~35 mm lower than drawn (¹²B 30–32, captures 38–40), x −12, z −6 mm, ~7° lean. Step 8 is complete.
    All Geant4 samples have the capsule centred at the drawn height, so acceptances and pair predictions still carry the wrong position.
    Test at the measured position (`capsule_pose/README.md`): the predicted pair fraction does not change for ¹²B (0.98 ± 0.02) and does not rise for captures (0.89 ± 0.2), so the position does not explain the extra pairs.
    Old library he055e49 and the thin-plate tests were deleted from EOS on 2026-12-25 (Dylan); the extracted tables remain.
  - **New library: tested, approved by Dylan and submitted 2026-12-24, cluster 4887860** (at most 250 jobs at once; output EOS `full_sim/neutrons_thermal_ear2_g3163d6b`). Next: steps, reduction and pair truth, then digitise and redo step 8. Files:
    `MX17_Geant/scripts/condor/ntof_library2/`, lxplus `~/condor/ntof/G4LIB1224/` (`prod.sub`: 500 × 1e7 neutrons, 765 core-hours, ~800 GB, binary `3163d6b_he055e49`).
    It has the measured Al cascade (`--al-cascade`), the Al mechanics (`--mechanics`) and a separate ¹²B sample (`--ion 5:12`, 1e7 decays, EOS `b12_cfrp_ear2_g3163d6b_m2`).
    Triggers per 1e7 neutrons (1e8 each, trigger 0.5 MIP): old 211; cascade only 158 ± 4; mechanics only 147 ± 4; both 95 ± 3. The mechanics act through the full 2 mm Al plate
    behind each SiPM wall (−17 % on ¹²B triggers, more on softer capture electrons). These tests had the plates at 1.7 mm (D 1.4); the table is corrected to 2 mm for the ¹²B sample and the production. **2026-12-28: the plates were not on the walls in July (`docs/SIPM_WALL_ALUMINIUM.md`), so these samples have 2 mm of Al too much.**
    Captures at 12–25 ms, data / simulation (`pair_deficit/lead/abs_newlib.py`): triggers 1.4 → 3.0; events with a track A 0.4 → 1.1, C 0.6 → 1.6
    (±5 % on the ¹²B subtraction moves the data by 50 % / 28 %). The excess early triggers have no track and are not explained (captures elsewhere in the hall are not simulated).
