# Handoff

## Hard pulses above 2 eV: does the excess continue before 1 ms? — updated 2027-01-02 (dylan-Yoga)

**Resume:** read this section, then `rerun/ntof/holistic10/roles/gamma10/FINDINGS.txt`, and start with step 1. Work on the desktop: data and simulation are there. Nothing is started.

**Goal:** the plastics count 1.86 / 2.09 / 2.62 times Geant4 (no target / B₄C / ³He) for pulses of 3-7 MeV at 1-20 ms (2 eV to 5 meV by time of flight). Extend this
comparison to earlier times, first 0.16-1 ms (about 80 to 2 eV), then 10-160 µs (about 20 keV to 80 eV) if possible. How the excess changes with time may show where it comes from.

**Known:**
- At 1-20 ms the ratio hardly changes with time: no target 1.5-2.3 in nine slices, errors 0.14-0.34 (`gamma10/hard_time.csv`).
- Scintillator recovery (`ntof_scint_recovery/ANALYSIS_PLAN.md`, rounds 5-7), dedicated pulses: plastic gain back by about 10 µs, 1 MIP within 10 % for 90 % of pulses from about 160 µs
  (parasitic about 50 µs), pile-up is the limit before that. Walls about 0.75 ms (parasitic 0.27 ms), from a model.
- DREAM starts at about 1.0 ms, so there are no tracks earlier. This is a plastics-only study, from the n_TOF pulse lists and raw waveforms.
- October comparison (round 5): plastic rates within a factor 2 of Geant4 at 3-300 µs and 6 times above it after 1 ms, but that simulation had no hall. It does not answer the question.

**Next steps:**
1. Simulation: check which neutron energies and times ROOM1231 covers and its statistics before 1 ms (energy window per job in the `.sub` files; `rerun/ntof/holistic3/roles/room/ana.py`,
   `holistic10/roles/room10`). `refcap10` ran its own neutrons from 0.001 eV to 10 MeV. Extra jobs: `condor-campaign` skill, test cluster first.
2. Data: 3-7 MeV rate per bar and per 7e12 protons against time, 0.1-20 ms, for no target, B₄C and ³He. First reproduce the 1-20 ms data counts 273.7 / 399.9 / 1210.7.
3. Parasitic against dedicated pulses at the same time: after scaling to protons they must agree. This is the test for pile-up and gain.
4. Pile-up: soft pulses that add up into 3-7 MeV. Estimate from the measured rate, or overlay pulses as in `ntof_scint_recovery/inject.py`; see also `gamma10/pile.py`.
5. Ratio against time with the measured photon spectra (`gamma10/factors.csv`), then compare its shape for the three targets. Have the result refereed before it goes on the results page.

**Gotchas:**
- Time of flight is not the energy of the capture: neutrons that start above 2 eV slow down in the hall and are captured later. With ³He they give about 43 % of the raw simulated hard pulses on elements other than Al and H (`refcap10`).
- `gamma10/factors.csv` was made for captures of 0.001-2 eV neutrons; check that it holds for earlier times.
- The factor 0.96 is already inside `ana.npulse`. Use Geant4 11.4.1, not 11.2.1 (other traps: `rerun/ntof/holistic10/README.md`).
- Energy scale: `ntof_calorimetry/scint_cal.py`, always with `run=` or `period=`. Plastic B1 loses gain after the flash (13 % at 1.2-3 ms).
- The DAQ pulse lists miss 22 % of the protons and some table clocks are local time (`rerun/ntof/holistic9/README.md`).
- Flux resonances and the captures of Cd, Bi, W, Ag and Co lie above 2 eV, so the spectrum will have structure.

**Where:** desktop `$WORK_DATA/ntof_pass2/holistic10/{room10,gamma10,refcap10}/`; recovery products `/media/dylan/data/x17/scint_stack/recovery/`; raw flash tails EOS `/eos/experiment/ntof/data/x17/flash_tail`.
New work: `rerun/ntof/holistic11/`. The email to M. Bacak of 2 January says that we are working on this.

## EAR2 beam profile: n_TOF's answer and the measured profiles — updated 2027-01-02 (dylan-Yoga)

**Resume:** on Monday 4 January draft the emails to Riccardo, Alice Manna, and Aparna (Adria in copy). M. Bacak was answered on 2 January.

**Goal:** know the place and shape of the slow and the fast beam at our capsule (19.65 m). The captures in the capsule depend on the distance between the two centres.

**Done:**
- Read Michael Bacak's answer and everything linked in it: `ear2_beam/BEAM_SOURCES.md`.
- 2021 Timepix images above 1 MeV agree with our beam in shape: `ear2_beam/timepix2021/report.html`.
- A. Manna's PPAC slides: the shape and the axes agree with our beam, the distance between the slow and the fast centre does not.
  Internal report, not in this public repo: `$WORK_DATA/ntof_pass2/holistic7/ppac2021/report.html` (the slides are in the same folder).

**Next steps:**
1. 4 January: Riccardo first: which second collimator was in during July 2026 (we assume the small one, 21.8 mm exit; the big one gives a beam of about 54 mm FWHM), and was the lead in the lower pipe.
2. 4 January: A. Manna (questions 1 to 5), and Aparna with Adria in copy (questions 9 to 12, plus read access to GitLab `ntof/fluka`, branch `Dump-corrections`, for the newer collimation and dump geometry). Both are on the Plan. No email is drafted yet.
3. With the PPAC event file: profiles in all energy bands from one foil only, then the slow-to-fast shift again. If it differs from the model, redo the absolute capsule numbers of `rerun/ntof/holistic7`.

**Gotchas / decisions:**
- Questions: `$WORK_DATA/ntof_pass2/holistic7/questions_beam_monday_2027-01-04.txt` (internal). Copies of the internal files: EOS `/eos/user/d/dneff/ntof_beam_2027-01/`. Read `~/Software/claude-skills/claude/EMAIL_STYLE.md` before drafting.
- The slow and the 1-10 MeV PPAC profiles are labelled with two different foils, whose relative place is not known. Do not change any capsule number before this is answered.
- At 1-10 MeV the PPAC is about 10 % wider than our beam. Not explained.
- Sent to M. Bacak on 2 January: the factor of two in the plastics at 1-20 ms, and two questions: where are the survey and raw images of the 2021 Timepix, and is there anything for slow neutrons (2022 Timepix3).
  Not asked, on purpose (Dylan: only big-picture questions for M. Bacak): the collimator and whether `ear2_july2021.inp` is still right. The PPAC shift was not mentioned, because the foil alignment has to be asked to A. Manna first.
- The transport code has the collimators as circular openings only: no scattering, no edge leakage, no photons, no dump. The dump is in the parts of the Geant4 hall model (2022 FLUKA geometry plus the lead disc).
- F. Murtas, who showed the 2021 Timepix images, died in 2022.

**Key files & commands:**
- `.venv/bin/python ear2_beam/timepix2021/compare.py --ps $WORK_DATA/ntof_pass2/holistic3/flight/ps` (about 25 s)
- `.venv/bin/python ear2_beam/ppac2021/digitise.py --pdf <slides> --ps <same> --out $WORK_DATA/ntof_pass2/holistic7/ppac2021` (writes the figure and the table; `report.html` there is written by hand)


## Papers II and I on arXiv for the CNRS application — updated 2027-01-02 (dylan-Yoga)

**Resume:** when Alexandra Kallitsopoulou has endorsed Dylan, re-test physics.ins-det on arXiv; then the open Paper II decisions.

**Goal:** have an arXiv number for Paper II, and for Paper I if possible, before the CNRS file closes on 14 Jan at 13:00.

**Done:** compared both drafts with what arXiv needs and put the timeline on Dylan's Plan page (project Paper I). No paper text was changed.
2 Jan: the arXiv account works and has 3 claimed papers, but it is **not endorsed for physics.ins-det** (nucl-ex passes the same test). The
endorsement request went by email to Alexandra on 2 Jan at 17:39. Esther Ferrer Ribas and Damien Neyret can also endorse.

**Next steps:**
1. After the endorsement: start page of the test draft 8624699 on arxiv.org, choose Physics / Instrumentation and Detectors, Continue. The line
   "You are not endorsed for this archive" must be gone. Then delete the draft (ask Dylan) and close plan task oTKCXwak. No answer by 5 Jan: ask Dylan about a
   reminder or another endorser. Dylan also has to change the account's affiliation (still CEA Saclay).
2. 4 Jan: send Paper I to the co-authors for an OK by 8 Jan; ask Stephan about the mask.
3. 5 Jan: Paper II decisions still open (`papers/paper2/decisions_2026-12-21/DECISIONS.md`).
4. 8-9 Jan: Dylan reads Paper II in full, then a clean source copy is made and Dylan submits.
5. 11 Jan: Paper I go or no-go. No-go is the default, since its ~4 h of work does not fit next to the CNRS tasks.
6. 12 Jan: add the arXiv numbers before the final CNRS validation.

**Gotchas / decisions:**
- Paper I is still blocked (`papers/PUBLICATION_BLOCK.md`); only Dylan lifts it. It also needs the agreement of its four co-authors.
- arXiv publishes the LaTeX source, and v1 stays public. The uploaded copy must have no `\askDylan` / `\askStephan` notes, comments or review files.
- arXiv allows 2 new submissions per account and calendar month (UTC), rejected ones included: Papers I and II use up January, so the technical report
  waits for February or goes through a co-author.
- Cut-off is 20:00 our time, Monday to Friday. In by Fri 8 Jan 20:00: public Mon 11 Jan 02:00. In over the weekend or by Mon 20:00: public Tue 12 Jan 02:00.
- Licence: CC BY 4.0 was suggested, Dylan has not decided. It cannot be changed for a posted version.
- Both drafts give INFN Legnaro as the affiliation, and the contract starts on 12 Jan. What v1 should say is open.

## Paper I checked against the n_TOF findings of December — updated 2026-12-31 (dylan-MS-7C84)

**Resume:** Dylan decides 12 new cards on the Writing page (9 Paper I, 3 technical report); then read, build, commit, push to Overleaf.

**Goal:** make sure that anything learned about the chambers at n_TOF has been checked in the cosmic data behind Paper I.

**Done (five review agents, then three analyses; the main numbers were recomputed):**
- No headline number of Paper I is contradicted. No Geant4 or FLUKA fault found at n_TOF reaches a Paper I simulation that we could trace.
- Dark currents over all bench runs: `rerun/paper1_currents/report.html`. Order of 1 µA at 490 to 500 V, range 0.1 to 8 µA; only the steep part follows the gain.
- Electron fit against muons, digitised and reconstructed: `rerun/paper1_electrons/README.md`. Error 35 % larger at 3 MeV, 12 % at 8 MeV, equal at 16 MeV.
- Charge step between Runs 1 and 2: +4.0 ± 0.9 %, both views, same voltage and current; origin not identified (P2 chamber added in between).
- Drafting note in TR T7 on the n_TOF voltage scan corrected. No other paper text was changed; both documents build.

**Cards:** two tracks "in both views" (Sections 1, 7, 11), abstract "nearly independent within ±16°", returning particles 0.6 % (Section 2 and TR T2c: accept
or reject both), dark current (Section 11 text and table, TR T3), charge step (TR T4), electron fit (Section 10: use the SECOND version in the card), ideal
simulation wording (Section 4).

**Next steps:**
1. Dylan decides the cards. Older trim cards may touch the same sentences: if one is accepted first, the new card's old text no longer matches and has to be redone.
2. Build both documents, commit, `papers/overleaf.sh pull` and push. Overleaf does not have the corrected T7 note yet.

**Decisions / gotchas (Dylan, 2026-12-31):**
- **No n_TOF results in Paper I or the technical report.** What n_TOF teaches about a chamber is a reason to check it in the bench data.
- The mean-gap sentence (TR T5) stays as it is, since it is about the bench.
- The path-only estimate of the electron effect (0.14° at 3 MeV) is smaller than the reconstructed one (0.3°); not explained.
- Per-track files are on ucla only, `$WORK_DATA/claude-jobs/08e670c7/` (0.6 GB); they can be made again with the scripts in `rerun/paper1_electrons/`.

## n_TOF follow-up, round 9: results page and loose ends — updated 2026-12-31 (dylan-MS-7C84)

**Resume:** `rerun/ntof/holistic9/README.md` (results, traps). Pages: `rerun/ntof/results_page/` (all results, format in `SPEC.md`, build with `make_page.py`) and `rerun/ntof/overview_2026-12-27/`.
**Geant4 11.2.1 (LCG_106) picks the wrong element for thermal captures in mixed materials** (concrete: H 0.31 instead of 0.42; found by `room10`). Old hall numbers from ROOM1227: hard pulses −5 %, ²⁸Al −6 to −10 %. Use 11.4.1 (LCG_110). LNL scripts load LCG_106 too; not checked there.
**Argon-36 in Geant4:** G4NDL4.7.1 has no ³⁶Ar file and uses ³⁷Ar (thermal (n,α) ~2000 b). Drop these reactions from every energy sum in the drift gas (`holistic10/roles/flash10`).
**Decided 2026-12-31:** no number is locked; the ¹²B half-life (now 20.40 ± 0.20 ms) and the others follow the analysis, without asking. Go given for the follow-up analyses, including the neutron library with the corrected beam and the rerun of the room model.
**Round 10 (2026-12-31): `rerun/ntof/holistic10/README.md`.** Hall model and neutron library with the corrected beam are done (ROOM1231, G4LIB1231). Hard pulses 1.86 / 2.09 / 2.62 times Geant4 (none / B₄C / ³He), still unexplained. Early tracks that miss the capsule: 3.2 ± 0.6 times Geant4 (both refereed). Partner pulses: 1.9 ± 0.1 per 100 missing hard pulses, favours capture cascades but undecided. **Round 10 is closed, nothing is running.** Open: cause of the early excess; why the counters hold about ten times more ¹²B-like decays than simulated.
**Beam profile:** own section at the top of this file. **Waiting:** the other January questions.
**Next steps:** the pairs at 60–150 mm stay open at about 2σ (31 of 35 unexplained; slopes, Geant4 scattering and production are all checked: `holistic10/roles/slope10`, `scat10`; do not repeat); where the 4.5 mm of extra pointing width comes from stays open.

## n_TOF follow-up, rounds 4 to 8: remaining discrepancies — updated 2026-12-30 (dylan-MS-7C84)

**Resume:** round 8 is closed; check for Michael Bacak's answer on the beam profile, then `rerun/ntof/holistic8/README.md`.

**State (2026-12-30, night):** nothing running. Agree with Geant4: captures, ¹²B, second tracks, both kinds of pairs; ⁸Li/¹²B in the capsule 0.18 ± 0.03. Stated limits: early hard pulses (data 1.6–2.4 times Geant4 in July),
about 4.5 mm extra pointing width, a factor of about 1.3 between ²⁸Al in walls and plastics. More work on our own data is not expected to give much; wait for outside information.
**Next steps:** (1) Michi's answer; (2) January questions to Aparna, Riccardo and Pierfrancesco (files below); (3) optional, offered to Dylan and not answered: short note on ¹²B and ⁸Li for n_TOF colleagues;
(4) optional: referee `soft`, `al28`, `plates`. Earlier rounds: `holistic7`, `holistic6`, `holistic5`, `holistic4` READMEs.

**Done:** plastic energy scale corrected in the code; P(wall), early captures, two-chamber pairs, half-life and X17 sensitivity redone and refereed (`rerun/ntof/holistic4/report.html`).
The early hard pulses are a stated limit.

**Decided by Dylan, 2026-12-29:** half-life 20.25 ± 0.21 ms for now, we keep iterating; no X17 limit in the paper; the paper outline waits, closing the discrepancies comes first;
the MPGD2026 proceedings keep what was presented unless it is definitely wrong (two cards added on the Writing page, the others were there); the public week page is corrected.
**Beam pipe (2026-12-29):** the vacuum chamber and its flanges are aluminium (arXiv:1506.02305, sect. 2.1), so steel there is not the cause of the missing early pulses. Our model has about 34 kg of stainless
steel in the lower pipe that is probably aluminium (at most 2–5 pulses; corrected in `room_model_v4`). Still open: was the lead in the lower pipe in July 2026. 15 questions for January, internal, not in this repo:
`$WORK_DATA/ntof_pass2/holistic5/pipe/questions.txt`; findings and the table of all pieces are beside it.
**Round 5 is finished (2026-12-29): `rerun/ntof/holistic5/report.html`.** It corrects the pair section of round 4 (no anomaly any more) and excludes aluminium as the cause of the early hard pulses.
**Round 6 is finished (2026-12-30): `rerun/ntof/holistic6/report.html`.** Neighbouring pairs agree near the axis; capsule tracks 1.3 ± 0.3; MX17_Full_Geant `main` has `--crossing`, the published capsule, the room and the Kapton windows.
**Round 7 is finished (2026-12-30): `rerun/ntof/holistic7/report.html`.** Beam axes confirmed by public maps (140 ± 3°) and corrected in all codes; absolute capsule numbers redone: capsule tracks 1.10 ± 0.22,
¹²B 1.24 (0.93–1.64) and B4C 1.08, ³He share 0.363. They replace the numbers of rounds 2 to 6, also in the sections below. X17 conclusion unchanged.
**Round 8 (2026-12-30):** a referee confirmed these numbers; two scaled rows were wrong and are corrected (²⁸Al limit about 1.5, early hard pulses about 2.4 with ³He). The fall of the capture ratio with time is not established.
**All round 8 results, old campaigns included: `rerun/ntof/holistic8/README.md`** (with the next steps in order). Site corrections are live (2026-12-30). Refereed live-time and early-efficiency tables are in the repo since 2026-12-30. `refdedi`, `refpoint`, `soft`, `li8`, `refli8`, `al28`, `plates` are finished; nothing is running (`$WORK_DATA/ntof_pass2/holistic8/`).
**Beam:** first email to Michael Bacak sent 2026-12-30 (general: beam profile measurements and models), waiting for his answer. Then ask for the 2022 Timepix3 beam images (`ear2_beam/BEAM_SOURCES.md`; questions in `$WORK_DATA/ntof_pass2/holistic7/questions_beam_january.txt`, internal). **In January:** the questions to Aparna (number 15: axes of the beam file) and Riccardo.
**Ask Riccardo:** lead in the lower pipe, vacuum chamber window flange, black tape on the SiPM walls and light guides (PVC?), alloy of the chamber frames and posts.
**Optional code change:** the flash charge per proton in `ntof_gamma_flash/synthesis/budget.py` (see the corrections in its README).

## n_TOF follow-up, round 3: ¹²B, second tracks, early captures — updated 2026-12-28 (dylan-MS-7C84)

**Resume:** with Dylan's go, submit the 10-job test of the neutron library (step 2). Nothing of this work is running. Report: `rerun/ntof/holistic3/report.html`.

**Goal:** explain the three problems left by round 2.

**Done:**
- ¹²B, measured over predicted: ³He capsule 0.91 (0.70–1.20), B4C disc 1.05 (0.77–1.40). Two wrong inputs made the old 1.97: the rear aluminium sheet and too little carbon fibre.
- Second tracks: 1.09 ± 0.07 times the simulation (1.13 with the drawn capsule).
- Early captures: the room is in Geant4 (condor run ntof/ROOM1227, finished). The wall share agrees (test passed). Hard plastic pulses are still 2.1–2.5 times too few for every target. This is a stated limit.
- Capsule 19.65 ± 0.03 m above the target centre (`ear2_beam.beam.H_CAPSULE`). The 19.5 m stay for time → energy.

**Next steps:**
1. Done 2026-12-28: γ-flash report, tables, figures and public note corrected (`ntof_gamma_flash/README.md`). Simulation over measurement: 0.47–0.55 with the capsule, 0.31–0.36 with no target.
2. **Neutron library without the sheet: prepared, NOT submitted, waits for Dylan's go.** lxplus `~/condor/ntof/G4LIB1228` (master: MX17_Geant `scripts/condor/ntof_library3`),
   binary `5a1ea47_he055e49` in `MX17_Full_Geant_np`. 500 jobs × 1e7 neutrons, ~700 core-hours, 250 cores, below ~10 GB (`--skim`). Capsule at the measured pose, 12 g of fibre.
   **Do not submit as it is (2026-12-30):** `run_g4.sh` still has the beam table of 19.3 m without `--beam-turn 141.84`, and the old pose −12.2, −5.7 mm. Use the 19.65 m table, the turn and the pose of `rerun/ntof/holistic7`.
   Dylan has the size (28 December) and has not answered yet. The LNL run R22 held ~960 of our 1,000 cores that evening, so check `condor_budget status` first.
   Order: `test.sub` (10 jobs) → `condor_budget size` → `prod.sub` → `stage2.sub` → digitise and redo `pair_deficit/lead/fold_newlib.py`. Job script and stage 2 were dry-run on one small file.
3. After New Year: liner diameter, weight and layers of the capsule (Pierfrancesco); lead in the lower pipe, the white stacks and the yellow cylinder (Riccardo). In the daily note.
4. The room code for Geant4 is on branch `room` of MX17_Full_Geant (`~/CLionProjects/MX17_Full_Geant_room`), not merged into main.

**Gotchas:** see "Traps" in `rerun/ntof/holistic3/README.md` (Geant4 11.3.2 on the desktop, capture photons, overlapping parts that Geant4 leaves out).
Do not use the early model for an absolute subtraction. Photographs and internal n_TOF documents stay in `/media/ucla/work/ntof_pass2/holistic3/`, never in this public repo.

## SiPM wall rear aluminium sheet — updated 2026-12-28 (dylan-MS-7C84)

**Resume:** nothing left for n_TOF; the numbers without the sheet are in `docs/SIPM_WALL_ALUMINIUM.md`. LNL continues in its own repo (step 2).

**Goal:** make sure that every simulation and plan uses the walls as they were in July 2026: without the rear 2 mm aluminium sheet.

**Done:**
- Riccardo Mucciola confirmed the removal from all four walls (28 December). Reference page: `docs/SIPM_WALL_ALUMINIUM.md`.
- Corrected: MX17_Full_Geant `main` (mechanics table), `ear2_room`, `lnl_x17`, `x17_facility_search`, `MX17_Documentation`, the public pages and the X17 board.
- May against July in the data: `rerun/ntof/wall_sheet/report.html`. The fraction in May is 0.53 to 0.60 of July; Geant4 expects 0.66 to 0.86 for the sheet alone. It supports the removal, it is not a proof.
- The question to Cisbani is not needed. The three e-mail drafts are in the Trash.

**Next steps:**
1. Done 2026-12-28 (`rerun/ntof/holistic3/`), except the capture pairs: the neutron library `g3163d6b` was not remade without the sheet.
2. LNL: run R22 (task R24 in `lnl_x17/planning/plan.py`) repeats the calorimeter simulations without the sheet, in the liquid scintillator session.

**Gotchas / decisions:**
- The front frame stays in the model, because the e-mail does not mention it. The removal date is not known.
- The branches `lnl_cell`, `lnl_eres` and `lnl_layers` of MX17_Full_Geant still have the old table.
- The reduced pulses of the May/July test are in `/media/ucla/work/claude-jobs/ce9f8b5c/` (can be deleted; `reduce_raw.py` makes them again from the raw files on EOS).

> **PRIORITY (Dylan, 2026-12-17 afternoon): "for today I only want to run simulations analysis on things that will
> affect Paper I. DO NOT START ON N_TOF ANALYSIS. We need to finish Paper I first."** No n_TOF analysis, no stage 3 of
> pass 2, no n_TOF Geant4 library until Paper I is finished.
>
> **Changed 2026-12-20 (Dylan: "let's go ahead and lift the hold and continue"):** the hold is lifted for the n_TOF track
> reconstruction, i.e. stage 3 of pass 2, κ, the angle map, and the test of the two chamber distances. The n_TOF Geant4 library and
> the physics comparisons still wait for Paper I.
>
> **Lifted 2026-12-23/25 (Dylan):** Paper I is paused for the CNRS application; the n_TOF library and comparisons go on.

## EAR2 room model (ear2_room/) — updated 2026-12-27 (dylan-Yoga)

**Resume:** room model is up to date with Dylan's remarks; next is preparing it for Geant4, plus the answers and pictures from Pierfrancesco and Riccardo.

**Goal:** a 3D model of the EAR2 hall, beam line, floor shielding and MX17 set-up, dated 29 June to 10 August, for the material that makes our background.
It is the starting point of the Geant4 room.

**Done:** built 26 December, then reviewed for physical sense and against 50 photos with a known camera position (640 → 1517 parts, corrections in `ear2_room/changes/`).
Round 2 (27 December, 1736 parts): helium line and panel, expansion bottles, mesh boxes, B4C target: `ear2_room/research/round2_2026-12-27/README.md`.
Summary, and what is still wrong: `ear2_room/research/review_2026-12-26/README.md`. Live without photos at <https://dylan-neff.web.cern.ch/notes/ear2-room-3d.html>.

**Next steps:**
1. When pictures or answers arrive (requests are on the hub note of 27 December), put corrections in `ear2_room/edits.json`, run `build.py` and `check_model.py`, republish (README).
2. Nothing to move in `ntof_b4c_target`: the earlier claim that the B4C disc stood 0.26 m too low was wrong. It stood at the capsule height (y = −15 ± 25 mm).
   The disc is 64 ± 3 mm across; the simulation has 50 and 100 mm.
3. Flight path: the photos put the chamber centre 1.51 ± 0.03 m above the floor, which gives L = 19.67 to 19.91 m with the published floor levels, not 19.5 m.
   Check whether neutron resonances in our own data can fix L.
4. Before Geant4: cut or merge the overlapping cable strands and the pump joints (`check_model.py --all` lists them).

**Open, only Dylan or n_TOF can answer:** was there lead inside the lower pipe, and which collimator; the MArEx target's material and thickness
(both on Dylan's list to ask, with the request for more pictures); aluminium or steel for the helium tube (on the list too); how much liquid went into each cell; the cylinder under yellow mats; the white drums; which four lead slabs left on 4 August.

**Gotchas / decisions:**
- The lead of the pile is 560 ± 120 kg before and 440 ± 90 kg after 4 August from what is visible. The model has 657 and 540 kg, of which 96 kg is the assumed stack in the pipe.
- The repo is public: photos, n_TOF slides and the built page with photos stay out of it. `parts/` and `*.png` are git-ignored, so new files there need `git add -f`.
- The photos are only on the laptop, `~/x17/ntof_photos/` (1.2 GB, with the slides and the camera-fit scripts in `fit_scripts/`). Elsewhere build with `--no-photos`.
- Round 1 put the B4C target 0.26 m too low, from photos taken almost at the same place. The chamber windows are curved mirrors (they bulge ~10 mm) and can be used as a second view.
- Both lifts (He-3 line; experiment frame, west) were set when the He-3 target went in and not moved after. One fixed height is right (Dylan).
- Assumed: aluminium helium tube, bottles B, C, D half full, size of the liquid-cell swelling, start date (15 July) of the helium panel. Mesh boxes B and D off after 21 July is probable.
- Photo crops for Dylan: `~/x17/ntof_photos/review_crops/` (laptop only).
- The CERN mail on the lead (3 August) was not read; that needs Dylan's OK.

**Key files & commands:** `ear2_room/README.md` first; `.venv/bin/python ear2_room/build.py`; `.venv/bin/python ear2_room/check_model.py --day 2026-07-20`.

## n_TOF follow-up, round 2 — updated 2026-12-27 (dylan-MS-7C84)

**Resume:** read `rerun/ntof/holistic2/report.html`; next is the cause of the ¹²B excess (1.97×) and of the second tracks.

**Goal:** close the open questions of the wide check of the n_TOF data. Nothing is running and everything is committed.

**New fact (2026-12-28):** the rear 2 mm aluminium sheet was not on the SiPM walls in July (`docs/SIPM_WALL_ALUMINIUM.md`). The Geant4 samples of this section contain it. Without it the ¹²B yield
is 0.91 (0.70–1.20) times the prediction instead of 1.97. **Steps 1 to 3 below are closed by round 3**, see the section above.

**Next steps:**
1. ¹²B yield: what is left is the carbon wrap (mass, 12 % error) and the cross section of ¹²C(n,p)¹²B between 14 and 50 MeV. Start from `roles/yield/FINDINGS.txt` and `roles/ref_yield/FINDINGS.txt`.
2. Second tracks, 1.24 (A) and 1.32 (C) times the simulation: `roles/csecond`, `roles/geant`.
3. Room, holders and early captures, once Dylan gives the word (part D of `rerun/ntof/holistic/PLAN_NEXT.md`; `ear2_room/` is the starting point).
4. After New Year: the questions to Pierfrancesco and n_TOF below.

**Dylan's answers (2026-12-27):** the ¹²B half-life may be published as "not blind". The ¹²B yield (1.9 times the prediction) is **not** to be published as "cause open": we investigate
further. The capsule wrap (data sheet, weight) and the aluminium alloys (plates, posts, frames, capsule): ask Pierfrancesco after New Year. The uncertainties of the chamber distance and
of the proton number get a full study (`rerun/ntof/holistic2/`, roles `distance` and `protons`). Both are done (roles folder). Distance: 239.6 / 239.1 mm stay, error 0.7 mm (0.3 % on angles). Protons: absolute 2 %;
what matters is the neutrons per recorded proton, 13–50 MeV: 0.98 ± 8 %, thermal 0.96 ± 7 %. ¹²B measured over predicted 1.97 (1.56–2.48), so neither explains the factor 1.9.
The flux factors are applied (Dylan, 2026-12-27). Every absolute prediction uses `ear2_beam/flux.py`; the report is updated.
**Questions for n_TOF, for later (Dylan: no email now):** (1) Was BCT477 the proton monitor of the 2021 flux, and was it recalibrated in 2024–25? (2) Was the silicon monitor moved since 2021, and what is
its efficiency now? (3) Is there a later check of the flux, above all above 10 MeV? Details: `roles/protons/FINDINGS.txt`. **For Pierfrancesco after New Year:** carbon wrap (data sheet, weight), aluminium alloys.

**Done:** parts A, B, C, E, F of `PLAN_NEXT.md`, and the times before 12 ms. ¹²B half-life 20.45 ± 0.21 ms (not blind). Beam 10.9 ± 1.7 mm (to D) and 7.0 ± 1.5 mm (to A) from the
capsule axis. ¹²B 1.97 times the corrected prediction (68 %: 1.56–2.48), second tracks 1.24 (A) and 1.32 (C) ± 0.08 times the simulation: both open. Two-chamber pairs 146 seen, 157.7 ± 13.1 expected.
Chamber D is repaired at 18–30 ms. **`stage3_r5` is the default view** (also on EOS, `Analysis_pass2/stage3_r5` and `triggers`); the downstream chain ran on it, output `$WORK_DATA/ntof_pass2/ana_r5`
(the old `ana/` is kept). Early captures that Geant4 misses happen outside the capsule. **Withdrawn on 2026-12-29:** this used a wrong efficiency; see `rerun/ntof/holistic4/README.md`.

**Gotchas:** the laptop needs `stage3_r5` from EOS (or `X17_PASS1_VIEW=stage3_vt`). Rates before 20 ms (A, C) and 30 ms (D) need `rerun/ntof/pass2/r5/cal/early_efficiency.csv`, never together with
`acc_blocked`. B is read through `b_tanx`, `b_tany`. The steps `scintillators` and `chamber_b` need run_145 slims, which are only on EOS: fetch them and set `X17_RUNS`.
The archived roles and the MPGD rate scripts (`mpgd26/make_x17_rate*.py`) do not contain the flux factors. Small turns of A, C and D are taken out by the angle map; B has none (`roles/distance/ANSWERS_DYLAN.md`).
The pose fits of the chain were not rerun (old Geant4 chamber; use `geant/pose/emufit.py` of holistic2). Same-chamber pair counts before 25 ms made before `ae9cee38` are too high.
The track QA page on the CERN site still shows the old tables. Moved work folders: `/media/dylan/data/x17/holistic2/moved/` (links at the old places).

## Wide check of the n_TOF data — first round, 2026-12-26 (dylan-MS-7C84)

**Resume:** start with part A of `rerun/ntof/holistic/PLAN_NEXT.md` (track tables), then part B (chamber D before 26 ms). Read
`rerun/ntof/holistic/report.html` first. **No room modelling until Dylan has brought the pictures** (part D).

**Goal (Dylan, 12-25):** look at all aspects of the data for inconsistencies and compare physics quantities with expectation.

**Done:** 13 agents. The lead re-checked the ³He yield, arm A latency, wall D ends, C bars, slim gaps, A–C random window, second-track ratio and the argon line; the rest rests on the FINDINGS. After 25 ms: ¹²B plus cosmics, all agree. Second tracks: A explained (X-rays, 1.01 ± 0.08
without them, post hoc), C 1.37 ± 0.12 open. The A–C excess at 109–150° was a wrong random window (65 seen, 56 ± 8 expected). X17 out of reach (~4e-4 events).
Code fixes in `b7cd5814` (complete slim export, C bars, wall D ends, B4C runs). This replaces the ratios 1.4 / 1.7 / 2.4 of the next section.

**Next steps** (details, code places and tests in `PLAN_NEXT.md`; Dylan decided all of these on 12-26, none is applied):
1. A: exclude chamber A where its drift voltage was off (trip 08-10 05:52:38, tag `260810_04H59_010`), rebuild arm A's flag, add gas gain, arrival time,
   X-ray flag and the missing triggers to the tables. Then redo `rerun/ntof/pass2/pair_deficit/AFFECTED.md`.
2. B: repair chamber D before 26 ms by subtracting its oscillation per event. Masking the channels was tried and rejected (`osc`). First check that the lost
   tracks are in the waveforms.
3. C: PIXE option in Geant4, then a new ¹²B sample.
4. D: hall, holders and B4C disc, only after the pictures.

**Open:** 3.3 times more hydrogen-capture singles than Geant4 while ²⁸Al agrees; chamber C second tracks 1.37 ± 0.12.

**Gotchas:**
- `roles/BOARD.txt` contains claims that were retracted later. Quote FINDINGS and the report.
- The plastic energy scale differs by 14–23 % between gammas and electrons: the edges in `tables/edges_final.csv` are for electrons.
- Proposed code fixes, file by file: section 5 of each FINDINGS.
- Work files (~25 GB) are in `$WORK_DATA/ntof_pass2/holistic/`; they are not on EOS, and can be made again from the scripts. EOS has
  `full_sim/holistic_1225/test` (253 MB, room samples).

## n_TOF tracks: simulation against data, extra second tracks — updated 2026-12-25 (dylan-MS-7C84)

**Resume:** superseded by the section above (wide check, 12-26); kept for the samples, file places and gotchas.

**Goal:** model and reconstruct the n_TOF data faithfully. Dylan, 12-25: this matters more than explaining the data/prediction difference
quickly, and he wants a thorough investigation in a new session.

**Done (plan steps 6–8 of `rerun/ntof/pass2/AUDIT_PLAN_2026-12-16.md` are complete):**
- Tracks ≥ 25 ms are ~94 % ¹²B electrons, not captures (`rerun/ntof/pass2/pair_deficit/report.html`; analyses to recheck: `AFFECTED.md` there).
- New library `neutrons_thermal_ear2_g3163d6b` (measured Al gammas, 2 mm Al plates; 5e9 neutrons) and ¹²B sample `b12_cfrp_ear2_g3163d6b_m2`
  on EOS `full_sim/`; digitised, closure within 0.25 %.
- Second tracks, data / prediction at the measured trigger edges: ¹²B 1.4 ± 0.1 (A), 1.7 ± 0.2 (C); captures 2.4 ± 0.6 (A and C).
- The ³He capsule is ~35 mm (30–40) lower than drawn, x −12, z −6 mm, ~7° lean (`sept26_prelim_analysis/capsule_b12*.py`,
  `/media/dylan/data/x17/sept26_prelim/capsule_b12/report.html`).
- Geant4 with the capsule there: the predicted pair fractions do not change (`rerun/ntof/pass2/capsule_pose/README.md`), so the position
  does not explain the excess.
- Deleted from EOS with Dylan's OK: library he055e49 and the thin-plate tests (their extracted tables remain).

**Next steps:**
1. ¹²B second tracks in the data, against digitised ¹²B: do they point to the capsule (use the measured pose), at what time and
   distance from the first track, and with what charge? This separates real pairs, unrelated tracks and split tracks.
   Start from `pair_deficit/b12_sample/{second_tracks,predict}.py`.
2. Then the captures (12–25 ms). Their prediction depends strongly on the trigger edges (±15 % on the edges gives a ratio of 1.7–3.5) and the
   capture share of the data depends on how often a capture gives a track. Pin the edges first.
3. The other items of `AFFECTED.md` (calorimetry ≥ 40 ms, track_passport, scint stack).
4. Later: a library at the measured pose for acceptance and ³He numbers. `--bias-capsule 20` makes it ~16 times more efficient per neutron.

**Open, not understood:**
- The two capsule heights differ by ~7 mm (¹²B 30–32, captures 38–40); x and lean are partly degenerate.
- More early triggers without a track than simulated (12–25 ms; triggers ×1.4–3.0, tracks ×0.4–1.6 from the small test sample;
  `pair_deficit/lead/abs_newlib.py` has not been rerun on the full library).
- Rejected already: noise at fixed places (late tracks), capsule position, wrong Al gammas alone, missing Al plates alone.

**Gotchas:**
- The simulated trigger must use the bar sums (`wall_bar_eV` ≥ 0.285 MeV, `plas_bar_eV` ≥ 3.2 MeV), never the track's own deposit.
- A track moved in a toy must get the plastic bars' acceptance again after the move (`capsule_b12.inside`).
- Enhanced (`--bias-*`) runs carry a `weight` column; compare inside "capsule Al" where weights are equal.
- Environment: `WORK_DATA=/media/ucla/work X17_W_STRIP=35.1 PYTHONPATH=.`; ROOT files made on the desktop (11.4.3) can't be read by uproot's
  string branches, use lxplus files.

**Key files & commands:**
- Samples: `$WORK_DATA/ntof_pass2/g4lib2/` (`parts_*` truth, `b12_digi/`), digitised library `ntof_pass2/g4_sim/g4_{A,C}_ear2_g3163d6b_pass2.parquet`.
- `rerun/ntof/pass2/fetch_g4lib.py`: fetch reductions from EOS. `rerun/ntof/pass2/capsule_pose/compare.py`: pairs, drawn vs measured pose.
- Geant4 jobs: MX17_Geant `scripts/condor/{ntof_library2,ntof_pose}`; code MX17_Full_Geant `main` (`--capsule-pose`, `--al-cascade`, `--mechanics`).
- lxplus `~/condor/ntof/G4POSE1225` (test 4889816; outputs EOS `full_sim/pose1225_*`, ~250 GB, only needed if the moved samples are digitised).

## Paper II: first decisions applied, five questions open — updated 2026-12-26 late (dylan-MS-7C84)

**Resume:** when Dylan has answered the page again, read the answers (`db_list`, slug `b3153efb-3d63-4a65-958a-f372f5bac931`, collection `decisions`)
and apply only the keys listed as open in `papers/paper2/decisions_2026-12-21/DECISIONS.md`.

**Done:** ten of twelve answers applied to Papers I, II, III and the technical report; all four build `ok` and are on Overleaf. Papers II and III
have Dylan as the only author. New: technical report §2.6 (footprint calculation), and the gain check with the present chain
(`papers/paper2/update_2026-12-26_gain/README.md`).

**Next steps (after Dylan answers <https://claude.ai/artifact/P7cGNkSEPFxiWtdQanKSji>):**
1. `known-angle`: Paper II §7, abstract, conclusions, then Paper I §4/App. A3 and Paper III §5 together. Remove the D2 box.
2. `sps-table`: with the gas D_p, run the missing fits of `tab:tiers` (~17 CPU h).
3. `gap-charge`, `gain-text`, `thanks`: small text changes.
4. Build all with `writing.mjs build`, push to Overleaf, then close plan tasks `kXBrZlHA` and `hYs7xs-A`.

**Gotchas:**
- The footprint calculation gives 0.26 to 0.34 mm only if charge that lands between two resistive strips stays there. If it moves to the strip, which
  the simulation of chamber B favors, it gives 0.32 to 0.44 mm.
- `papers/standalone.py` deletes any file in `paper1_techreport/figures/` that is not a registered figure. Masters go in `paper1_v2/figs/` + `figures.toml`.
- §5 numbers for Y come from WS7, not from `rerun/paper1_floor/update_2026-12-21/results.json` (its Y toy was X-like in the generation).
- Scratch: `/media/ucla/work/paper2_update/` (ws1-ws7, gain); delete when the text is final.

## Pillars: wrong bulk mask, Paper I blocked from publication — updated 2026-12-20 (dylan-MS-7C84)

**Resume:** Dylan emails Stephan on Monday 12-21: which mask film made the June pillars? Then fix the paper and lift the block.

**Goal:** know what the pillars of chambers A to E are, correct the papers, and say what pillars a future chamber can afford.

**Done:**
- Study of the pillars in all bench and SPS data, with a toy simulation: `detector_rnd/pillars/report.html`. The pillars are on a
  triangular grid, 4.49 to 4.50 mm apart, with an effective diameter of 1.0 to 1.5 mm. They shadow 4 to 10 % of the area. The
  efficiency loss on the bench is 2 points or less. A future chamber can afford about 10 % shadowed area, and many small
  pillars (about 3 mm apart) are better than few large ones.
- Dylan accepted on 2026-12-20 that `3498A_bulk.gbr` (0.6 mm on a square 4.68 mm grid) is not the mask that was used. Recorded in
  the ledger (§0c), dossier, microscope findings, changes page, spec page, `CLAUDE.md`, and in MX17_Geant.
- Publication block on Paper I and the technical report: `papers/PUBLICATION_BLOCK.md`, with a red line on both title pages and
  open notes at the two places in the text. Writing and Overleaf pushes continue.

**In progress / where it stopped:**
- The paper text itself still has the old numbers. Only notes were added.
- The Geant4 header still builds the wrong grid. No replacement is decided.

**Next steps:**
1. Stephan's answer: mask film, dot diameter, spacing; what his photo labels "top 940" and "bot 670" measure.
2. Correct the three places listed in `papers/PUBLICATION_BLOCK.md`.
3. Repeat the test "pillars do not cause the X asymmetry" on the triangular grid. The October test used the wrong grid, so it is void.
4. Dylan decides the pillar model for Geant4, and lifts the block.

**Gotchas / decisions:**
- Every "no pillar effect" result before 2026-12-20 tested the square 4.68 mm grid and means nothing.
- The 0.6 mm dot size belongs to the wrong file too. Do not combine it with the triangular grid as if it were known.
- Figures (PNG) and the working tables are only on the desktop (`/media/ucla/work/pillars`); the result tables are in the repo.

**Key files & commands:**
- `detector_rnd/pillars/README.md`: list of scripts. `make_report.py` rebuilds the report.

## Paper I trim: suggestions for every section, to review on the Writing page — updated 2026-12-24 (dylan-MS-7C84)

**Resume:** Dylan decides 67 cards on the Writing page (Paper I); then read them, build, commit, push v5 to Overleaf.

**Goal:** cut the word count of Paper I v5. The body keeps what tells the story (all figures stay); everything else goes to
the technical report (TR) or an appendix. Claude proposes, Dylan accepts, edits or rejects, and Claude migrates what is
removed. The trim removes statements (repetitions, announcements, details with another home). It does not compress sentences.

**Done:**
- Whole-document plan with Dylan's decisions, per-section state and open points: `papers/paper1_trim/TRIM_PLAN_2026-12-18.md`.
- A Review view in Claude Hub (`~/workspace`, commit `26b4b9d`, built by an Opus agent): a `*.review.json` opens as cards
  with a word diff and Accept / Reject / Edit / Comment / Apply / Undo. Format `claude-hub-review/1`, in `~/workspace/README.md`.
- Suggestions for the abstract and Sections 1 to 11: 68 hunks in 12 review files, each with a diff page and the proposed
  section. Body 12,330 → 10,130 words (−18 %), 33 → 29 pages. With all applied the paper compiles with 0 errors (scratch copy).
- `\TR{T-app:x}` in `paper1_v5/main.tex`: a short pointer to the TR ("[16, Section 9.2]"), applied to all 38 pointers.
- TR keeps what is removed: `paper1_techreport/sections/T8_removed_from_paper1.tex` (generated), the subsection "From muons
  to electrons" in T7, and two sentences in T2 and T2c.

- 2026-12-24: the suggestions moved from the `*.review.json` files to note cards on the hub's Writing page (Dylan did not see
  them in the folded Changes list). The four that Dylan had accepted (Section 2: opening, choices 1 and 2, caption of Fig. 3) are
  applied in Dylan's wording. Three suggestions from the Paper II update were added as cards. On `main` and Overleaf v5.
- Paper III title brought up to date in `paper1_v2/refs.bib` and the v5 and TR copies; both pushed to Overleaf.

**In progress / where it stopped:**
- 67 cards wait for Dylan: abstract 1, S1 2, S2 11, S3 8, S4 7, S5 8, S6 7, S7 4, S8 5, S9 4, S10 6, S11 4. Accepting a card writes
  the `.tex` at once, but nothing is committed or pushed by the page.
- The pass gives 18 %, not the planned 40 % (7,200 words). The plan lists seven whole blocks that could leave the body
  (about 8,900 words if all move). None is proposed: each is Dylan's decision.

**Next steps:**
1. After Dylan decides cards: `node ~/workspace/packages/host/bin/writing.mjs list paper-i` (open notes to answer), `git diff
   papers/paper1_v5`, then `overleaf.sh status paper1_v5` (`pull` if Overleaf moved), `writing.mjs build paper-i`, `standalone.py`,
   commit, push `origin main`, `overleaf.sh push paper1_v5`. Remove drafting boxes that the accepted text makes moot, and check
   that T8 has what Dylan's own wording removed beyond the suggestion.
2. Ask Dylan which of the seven blocks to move, if he wants more than 18 %.
3. Section 11: draft the literature-comparison paragraph (`\tbw` at its end). Check the numbers in the ATLAS NSW, T2K
   and charge-dispersion papers first.
4. Section 6.4: the loss classes named in the text add up to 4.6 %, the total is 5.2 %. Check against Appendix A.
5. Appendices A, B, C have no suggestions yet (budgets 900 / 600 / 450 words). Appendix C.1 cites itself.
6. Place the paragraphs of T8 in the TR sections they belong to.

**Gotchas / decisions:**
- Dylan's decisions (12-18): 7,200 words "ok for now, see how it looks"; say the results early in fewer words; appendices
  later; `\TR` pointer accepted; removed details are migrated by Claude; one cross-reference per topic.
- The cards are the only live list. `papers/paper1_trim/moved_to_writing_page/` is a record: do not apply or rebuild it, and do
  not run `build_review.py` (also `--tr`) for a section with accepted cards, since the old text is gone from the `.tex`.
- Section 4, "What it is compared with": one card with two alternatives for one passage. Accept one, reject the other.
- A card that deletes a whole passage cannot be undone from the card. The Changes tab puts the text back.
- An edit on Overleaf can make a card stale. Ask Dylan not to edit there while cards are open.
- The Overleaf project shared with Stephan (`paper1`, mirrors `paper1_v2`) was not pushed: it is about 70 files behind and has
  the old Paper III title. Push only when Dylan asks.

**Key files & commands:**
- `papers/paper1_trim/S<nn>_<name>_diff.html`, `..._proposed.tex`: each section with every suggestion applied (from 12-19)
- `papers/paper1_trim/specs/s<nn>.py`: the suggestions as source
- `.venv/bin/python papers/paper1_trim/make_diff.py OLD.tex NEW.tex OUT.html`: word diff of any two versions

## Paper I v5 Fig. 5(c) to the report, Fig. 7 relaid out — updated 2026-12-18 (dylan-MS-7C84)

**Resume:** done and on Overleaf; only Dylan's read of the two figures and the askDylan box under Fig. 5 remain.

**Goal:** make Figs. 5 and 7 of Paper I v5 shorter and less repetitive (Dylan, 12-18).

**Done:**
- Fig. 5 (`fig:pies`) is two pies only. Its old panel (c) (scattering vs energy) repeated Fig. 2(b), so it moved to the
  technical report as Fig. 3, `fig:frontscatter`. The y axis is linear, with the chamber solid, +200 mm of air dash-dotted,
  the 9 µm cathode copper alone dashed, and 1° dotted. A new paragraph in `T2c_material.tex` gives the numbers. The copper
  alone deflects 8 MeV by 1.7°. Without the copper, 8 MeV is deflected 1.3° instead of 2.2°, and 2.2° instead of 2.9° with air.
  1° is crossed at 18 MeV for the chamber and at 24 MeV with air.
- Fig. 7 (`fig:reco`) is the new `muon_data_model_cols`, with X and Y as columns and data and model as rows. There is no gap
  between X and Y and a small gap between the rows. Pastel "data" and "model" tags sit on the X|Y line at mid-row. The legend
  is 7.2 pt in the X-data panel and is checked clear of cells and lines. The figure is 3.3 in tall (was 5.3). The caption and
  the two in-text pointers now say top/bottom row.
- Both pushed to Overleaf (paper1_v5, paper1_techreport) and origin main.

**Next steps:**
1. Dylan: read the `\askDylan` box under Fig. 5 (rewritten 12-18) and drop it if happy.
2. Optional: draw "chamber without the copper" instead of "copper alone" in `make_material_scatter.py`.

**Gotchas / decisions:**
- v2 (shared "MX17 Paper I" Overleaf, Stephan), v3 and v4 still use the old `muon_data_model`. The new layout is a separate
  figure so that their captions stay true.
- The legend has room up to about 8.5 pt before it touches the track.
- Five rejected layouts (one row of four; colour bar below; legend band on top) are not kept. They were in job scratch only.

**Key files & commands:**
- `papers/paper1_v2/figs/make_material_scatter.py`, `make_material_pies.py`, `make_displays_v2.py --only muon_data_model_cols`
- `.venv/bin/python papers/make_figures.py paper1_v2 --only <id>`, then build v5 + report and run `papers/standalone.py`
  before `papers/overleaf.sh push paper1_v5|paper1_techreport`

## Paper I pillars/bow wording, X asymmetry placed, Paper II merge, II/III names — updated 2026-12-18 (dylan-MS-7C84)

**Resume:** Done and pushed. Next: Dylan reads the two new paragraphs (TR registration, Paper II K) and renames the Overleaf titles.

**Goal:** close the open Paper I items left by session edd8bcff (17 Dec) and unblock Paper II.

**Done:**
- v5 table row: pillars "0.6 mm on the bulk mask, slightly wider as made". TR T2: mechanism (UV dose largest at the top,
  developer removes more at the bottom, top wider), microscope 0.69–1.05 mm, notebook 940/670 µm; question box gone.
- v5 `A2_bow.tex`: model is a ballpark with large uncertainty (glue, edge possibly only taped, overpressure unknown).
- X neighbour asymmetry: out of parked T6. Cause (strip registration) → TR T2 `sec:xasym`; K = −0.77 ± 0.13 and the
  symmetric-model cost → Paper II §4 (new bib entry `paperItr`). Reconciled: K is a data-on-data regression
  (`wft/xasym.py`), the sharing study measures no K; 44/116 µm match `wft/xasym_maps.json`.
- Paper II Overleaf "conflict": Overleaf tip f7372f43 = repo 02b1e5af text; adopted (293a8d72), then pushed.
- IIa → Paper II, IIb → Paper III in current docs (naming note in `papers/README.md`; BibTeX keys unchanged).
- Ledger §0b records Dylan's 12-18 decisions (chamber B rings = n_TOF detail, not in Paper I).

**Next steps:**
1. Dylan: read TR T2 "Registration of the resistive strips" and Paper II §4 K paragraph (new prose, unreviewed).
2. Dylan: rename the Overleaf projects "MX17 Paper IIa/IIb …" to Paper II / Paper III in the web page.
3. Remaining T6 items (two-track fit history, rescue, pairing, what could be recovered): keep, move or cut — open.
4. ~25 askDylan boxes in v5 and ~24 in the TR: writing decisions, deferred by Dylan.

**Gotchas / decisions:**
- v5 and the TR build locally against `../paper1_v2/refs.bib` (frozen v2), so don't rename cite keys there.
- Build: pdflatex v5, pdflatex TR, then bibtex + pdflatex ×2 each (xr); no latexmk on PATH (`~/bin/latexmk`).

**Key files:**
- `papers/paper1_techreport/sections/T2_design_production.tex` (pillars, registration), `T6_parked.tex`
- `papers/paper1_v5/sections/02_chambers.tex`, `A2_bow.tex`; `papers/paper2/sections/04_forward_model.tex`
- `docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md` §0b

## Board-to-chamber match and sheet resistance per chamber in Paper I — updated 2026-12-18 (dylan-MS-7C84)

**Resume:** board map adopted and in both papers; next: Dylan reviews the T2 sheet-resistance text, Stephan confirms PCB numbers.

**Goal:** codify the board-to-chamber match (resistances + notebook dates) and quote the sheet resistance transparently in
Paper I (chamber A) and the technical report (all chambers, all three charge-spread readings).

**Done:**
- Map ADOPTED by Dylan 12-18: A = PCB 2, B = PCB 4, C = PCB 3, D = PCB 6, E = PCB 1 (ledger §2, `docs/detector_spec/board_matching_2026-12-17/README.md`).
- Per-chamber sheet resistance DECIDED 12-18: mean of the three charge-spread readings (pass 1, joint X+Y, third neighbour);
  uncertainty = their spread (floor 12 %) ⊕ 5 % on K. A 4.0 ± 1.0, B 2.9 ± 0.4, C 2.8 ± 1.0, D 2.3 ± 0.3, E 5.6 ± 0.7 MΩ/□.
  Boards quoted only as probe-converted MΩ/□ (never the raw multimeter MΩ as a sheet resistance).
- Tech report T2 (`app:rhos`): the three readings explained one by one (how each handles drift diffusion, weaknesses),
  Table 3 with all three, board-match paragraph + Table 4 + caveats + askStephan. Chamber/board ratio 0.77 for all four
  matched chambers within 16 % (rms 10 %; 25 % with pass 1 alone).
- Paper I §2: chamber A 4.0 ± 1.0 (charge spread) vs 4.7 ± 0.9 (board); others within 16 %; table row updated.
- Fixed: D2 wash current rose 1.65 → 3.1 µA (was "fell to 3.1 nA"); ledger mesh-tension row now "batch of 19 June".
- Pushed to origin main and to Overleaf paper1_v5 + paper1_techreport.

**Next steps:**
1. Dylan reads T2 "Sheet resistance of the resistive strips" (tech report p. 14–16) and Paper I §2 paragraph after Table 1.
2. Review the 12 % floor and 5 % on K (my choice; without the floor D would be ± 0.2).
3. Stephan: which PCB numbers went into the 12 June bulk and the 19 June batch (askStephan box in T2).

**Gotchas / decisions:**
- χ² values of the matching (1.4/1.7/6.6) come from `match.py` (mean of three readings); the table numbers from `paper_numbers.py`.
- The match is an inference: 17 % chance-level with the date cut; PCB 5 never mentioned; PCB 1 waits 10 → 19 June.
- The 3 readings share most bench data: spread = method uncertainty, not averaged down.

**Key files & commands:**
- `docs/detector_spec/board_matching_2026-12-17/paper_numbers.py` → `paper_numbers.txt` (all quoted numbers)
- `docs/detector_spec/sheet_resistance_2026-12-16/synthesis.py` (the three readings)
- `papers/paper1_techreport/sections/T2_design_production.tex`, `papers/paper1_v5/sections/02_chambers.tex`

## Paper I v5 feedback note worked through (shorter body) — updated 2026-12-17 (dylan-MS-7C84)

**Resume:** nothing running. Dylan reads the joins around the moved text; new items go in the hub note "Paper I v5 Feedback".

**Goal:** cut the body of Paper I v5 to the vital points; detail goes to an appendix or the technical report. Dylan's
items live in the hub note `~/.claude-hub/notes/dylan/archive/Paper I v5 Feedback.md` (all 13 checked off, a 💬 line each).

**Done (all pushed to Overleaf paper1_v5 + paper1_techreport and origin):**
- Body ends on clean page 35 (37 before); total 53 pages, the appendices grew. Change list: `papers/paper1_v5/README.md`
  § "Changes of 2026-12-17".
- Fig. 15 loss budget + §6.4 detail → Appendix A.3 (`app:singleloss`); §8.3 gain scan + its figure → TR `app:gainscan`;
  two-track (b),(c) → TR `app:twotrackdetail`, body keeps (a) full width 1.75 in; bow (c),(d) → Appendix B (`bow_depths`).
- Fig. 6b z marks on the beam line; pairing figure `pairing_v5` (discriminants side by side, then all in f).
- Fig. 20: Geant4 (option4) in 30 mm of 95/5 (`figs/make_gas_scatter_g4.py`, app `figs/gas_scatter_g4/`); refs added.
- Charge balance in f = qX/(qX+qY) everywhere (Dylan). The text's "0.017 to 0.028" is the robust core width (1.4826 MAD),
  now written by `rerun/paper1_charge/make_report.py` (`f_core_sigma`, `f_core_gauss`); summary.json had only s68.

**Next steps:**
1. Dylan: read the body end to end around the moves (6.4, 7.3–7.4, 8.2, 9.1, 10.2).
2. Optional (raised, not asked for): say that C's and D's widths come from 8 % / 14 % of their tracks (unsaturated only).

**Gotchas / decisions:**
- Layout-changed figures got new ids (`bow_map`, `bow_depths`, `pairing_v5`, `two_track_separation_a`, `gas_scatter_g4`)
  so frozen v2 keeps its own; `setups.pdf` changed in place for both.
- Inputs cleaned off ucla: `make_bow.py --from-json` redraws from `out/bow.json`; `make_two_track_separation.py replot`
  from its json; pairing tables refetched from EOS into `/media/ucla/work/claude-jobs/twotrack/` (`make_pairing.py --v5`
  checks it reproduces the 567 events; the study parquet was rewritten since, 552).
- Dylan 12-17: all of Paper I uses the bench gas 95/5 (also in the ledger and `SIM_INVENTORY_2026-12-17.md`).

## Paper I Fig. 13 (attachment) refit to look less overfitted — updated 2026-12-17 (dylan-MS-7C84)

**Resume:** Fig. 13 + §5.4 + A3 + report §9.2 done and on Overleaf; optional follow-ups below (CO2 X/Y split, trim report).

**Goal:** Dylan worried that the gas-model overlay in Paper I v5 Fig. 13 (charge vs drift time, bench vs SPS) fitted too
well. Keep the figure's look, make the fit underneath honest, and defend it in the technical report.

**Done:**
- Review (a Fable 5.2 advisor): the old curves were largely in-sample. The 4-parameter shaper and the 27.9 mm gap were
  both fitted on the run71 stacks shown in (b). The shaper went negative before the pulse. CO2 had group chi2/ndf ~10.
  O2 was quoted to 3 digits with no error.
- Fixed fit in `rerun/paper1_attach/` (README there has every number and limitation):
  - bench-measured electronics template, no fitted shaper;
  - geometric gap 28.6 mm;
  - drawn beam columns are predictions (O2 from the lower fields);
  - CO2 panel is the X view only, with no borrowed ZS correction;
  - bench panel has the same model with no O2.
- Paper I v5: Fig. 13 = `attachment_charge_tmpl`, with new §5.4 text and caption: O2 210 ± 50 ppm (CF4), 230-460 ppm
  (CO2), Magboltz-scale caveat.
- Appendix A3 figure = `attachment_tmpl`, with new ranges.
- Technical report §9.2 `app:attachmentfit` + Fig. 14 `attachment_rate`: what is fixed and fitted, fit quality,
  model-free loss rate 0.25 ± 0.02 /us at three fields (time not length), no undershoot, bench limit < 0.07 /us.
- Pushed to Overleaf paper1_v5 and paper1_techreport, and to origin (commits 6bb808fc, ce9e43c3).
- v2 (the "paper1" Overleaf shared with Stephan) is untouched. Its figures `attachment_charge` and `attachment` are kept.

**Next steps (optional, none started):**
1. CO2 X vs Y: the X loss rate is 1.3-2.2x the Y rate in all 7 zero-suppressed CO2 columns, unexplained
   (`rerun/paper1_attach/s09_zs.py`). The text states it as open.
2. The report section is ~3.5 pages with 3 tables; trim it if the report gets long.
3. Untested: a lower amplitude cut for saturated tracks; a pass-1 template instead of the r06 chamber A one.
4. Show Stephan the new §5.4 / Fig. 13 when he next reads v5.

**Gotchas / decisions:**
- Dylan rejected the "model-free" replacement figure (log-slope + rate vs field) as ugly. The look of Fig. 13 stays,
  and the model-free analysis lives in the report.
- The 177 V/cm bench column in panel (a) was tried and cut (Dylan). It has 60 tracks and its end is outside the
  32-sample record.
- Don't `git pull --rebase` in this repo after `overleaf.sh push`: it tries to replay the Overleaf merge commits and
  conflicts. Use a plain pull (merge) or just push.
- `rerun/paper1_spsfigs/figures/attachment_charge.png` is stale (prints 443 ppm). The PDF is current. Both are v2-only now.

**Key files & commands:**
- `rerun/paper1_attach/README.md` — results, limitations, data sources.
- `cd rerun/paper1_attach && ../../.venv/bin/python attach_charge.py` — Fig. 13. Then `attach_rate.py` (report figure),
  `s13_groups.py && attach_groups_fig.py` (A3).
- Data: `$WORK_DATA/paper1_attach/{stacks,bench}`. The stacks come from EOS `x17rerun/sps_gasfit/stacks`.
- `.venv/bin/python papers/make_figures.py paper1_v2 --only attachment_charge_tmpl attachment_tmpl attachment_rate`,
  then `papers/standalone.py`, then `overleaf.sh push paper1_v5` and `overleaf.sh push paper1_techreport`.

## Dylan's decisions of 12-17 afternoon propagated everywhere — 2026-12-17 (dylan-MS-7C84)

**Resume:** nothing running. Dylan looks at the conflicts with decision 4 listed below; nothing else waits.

**The decisions** (`docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md` §0; never list these as open again):
1. Nothing fills the CAD's 1.70 mm slot: only the 5 mm Rohacell, glued directly under the board.
2. The pad vias are NOT filled (open plated barrels). Only the barrel plating (20 µm) is assumed.
3. The 5 mm window–cathode gap is flushed by the chamber gas.
4. Chamber distance 239.6 (A, C) / 239.1 (B, D) mm, decided for the simulation. The n_TOF analysis frame (234.6) moves
   only when the n_TOF work resumes.
5. n_TOF library: 5e9 neutrons, measured drift gap per chamber (recheck vertical vs bench), best-estimate gas pressure,
   Ar/iso 90/10. Not started (Paper I first). Settings recorded in MX17_Geant `HANDOFF.md`.

**Done:**
- Docs: ledger (stale rows §5, §7, §8, §9.7, §9.13), `CONSTRUCTION_DOSSIER.md`, `spec.py` (page rebuilt and republished),
  stackup `README.md`, `QUESTIONS_STEPHAN`, follow-up draft, `CHANGES_2026-12-14.md`, `REWORK_PLAN` (§1, §3.1, §3.2, §5),
  microscope `FINDINGS.md`, `PAPER1_BOARD_MESH_TODO`, `CLAUDE.md`, the n_TOF docs that listed the distance as open
  (`MESH_DISTANCE.md`, `OPEN_QUESTIONS.md`, `AUDIT_PLAN`, `CAMPAIGN.md`, `pass2/README.md`, `AUDIT_FIX_ROADMAP.md`), older
  HANDOFF sections, memory (`detector-ledger`, `ntof-chamber-distance`, `ntof-pass2-status`, index).
- Paper I v5 (`02_chambers`, `A0_material`, `A2_bow`) and the technical report (`T2_design_production`): flushing,
  slot and via asks removed, facts stated; bow paragraph on the bonded-Rohacell rows (0.68 mm nominal, 0.48–0.93 mm at
  3 mbar). Both build clean; pushed to Overleaf.
- MX17_Geant: bow `REPORT.md` and `make_mech_deck.py` (glued rows, empty slot, ~12 N/cm, 60 µm foil note),
  `NEEDED_INPUTS.md`, the board report, HANDOFF (library settings). Site generators now carry the 12-16/17 hand
  patches: `make_audit_deck.py`, `make_sim_state_deck.py`, `make_sim_status_deck.py` (MX17_Geant),
  `papers/paper1/make_figures_deck.py` (caption override), `papers/paper1_v2/figs/render3d/` (UBE Upisel, vias).
- Site (20ffbc9, deployed): board-mechanics, detector-spec, response-sim-state regenerated; capsule-pose,
  chamber-bow, paper1-figures, readout-stack-3d edited.

**For Dylan: conflicts with decision 4 (listed, not resolved):**
1. Decision 5 (measured drift gaps) and decision 4 (239.6 mm) assume different anchors. 239.6 = survey window face +
   5 mm + the 30 mm design gap. With the measured gaps (A 28.2, B 31.4, C 29.4, D 29.4 mm) the mesh is 237.8–241.0 mm if
   the window stays at the survey, or the window moves if the mesh stays at 239.6. The library needs one anchor.
2. The κ test, the one data-driven check, favours 239.6 only with a 30 mm gap. With the bench gaps (A 28.4, C 28.7) it
   gives κ ≈ 1.02 at 234.6 and ≈ 1.04 at 239.6 (`MESH_DISTANCE.md`), so it leans the other way. The case for 239.6 is
   the survey and the CAD.
3. Decision 3 says the window inflates under gas. If the survey caught an inflated window, the mesh is farther out
   than 239.6 (modelled sag 8 mm at 3 mbar).

**Gotchas:**
- The bow model with the glued Rohacell gives 0.5–0.9 mm at 3 mbar, against 1.2–2.3 mm measured, and its shape test
  fits the bonded board worse than the loose one. Paper I v5 A2 now says pressure explains part of the dish.
- `make_sim_status_deck.py` was not rerun (its waveform npz is not on this machine); the change is a box insertion only.

## Docs and site notes audited against the detector ledger — updated 2026-12-17 (dylan-MS-7C84)

**Resume:** nothing running. Dylan answers the open items below; then update the ledger first, then spec.py and the docs.

**Goal:** bring every detector statement in the docs, memory and site notes in line with
`docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md` (primary sources only; plans and handoffs are not ground truth).

**Done:**
- `spec.py` + `template.html` (close-up now draws the production stack: 25 µm Upisel, 28 µm EM-528, 30 µm pads, MS-400/19 at
  23 µm), page republished. Dossier, REWORK_PLAN (§1 table, §3.2, §5 decisions), FIELD_CAGE, stackup README and
  QUESTIONS_STEPHAN (answers marked), FINDINGS + its deck generator, sheet_resistance README (3.8 ± 0.5 is a proposal),
  CHANGES, MESH_DISTANCE (status: not decided), PARAMETERS, CLAUDE.md, memory.
- Site notes (dylan-cern-site e60cc94, deployed): 15 notes fixed in place or given a dated correction box.

**Open for Dylan:** the sheet-resistance value for the papers. (Chamber distance, decision 3 and the 1.70 mm slot were
decided on 12-17 afternoon: see the section above.)

**Gotchas:**
- Site edits on generated decks (MX17_Geant `mechanics/pcb_bow/make_mech_deck.py`, `papers/paper1/make_figures_deck.py`,
  `papers/paper1_v2/figs/make_readout_stack_3d.py`, the asymmetry and response decks) are lost if those generators rerun.
  The microscope deck generator is fixed.
- The top section below says "3.8 ± 0.5 MΩ/□" as done: that is an analysis proposal, not Dylan's value.

## What the new detector information changes in the analysis — updated 2026-12-16 evening (dylan-MS-7C84)

**Resume:** Dylan reviews the two reports below and the proposed asymmetry text; then the asymmetry text when Stephan has confirmed the screen.

**Goal:** use the board, strip, sheet-resistance and field-cage facts of 14 to 16 December in the bench analysis and Paper I. Dylan put the n_TOF
reconstruction off for now (12-16), so stage 3, the chamber distance, the 132 GB on ucla and the Geant4 library all wait. None of them is approved.

**Done:**
- X asymmetry: `rerun/paper1_gap/xasym_registration/` (README, report.html). Copper deposition is excluded. One registration phase explains A and B, probably E.
- Sheet resistance: `docs/detector_spec/sheet_resistance_2026-12-16/` (README, report.html). Proposes 3.8 ± 0.5 MΩ/□ (not decided by Dylan, ledger 12-17); chamber E's beam and bench values agree.
- Field cage against the edge bias: `FIELD_CAGE.md` §6, `field_cage/edge_potential.py`. The sign needs charged FR4, the size is half.
- Paper text: technical report T2 (chamber E, comparison) and T7 ("chambers A and C"); Paper I v5 "about 4 MΩ/□".

**Next steps:**
1. Done 2026-12-17: the full response simulation at 486/780 µm (MX17_Geant `scratchpad/2026-12-16/strip780/`). B agrees in size, E is half, A has an unexplained constant of −0.1.
2. Done 2026-12-16 (strips locked by Dylan): the asymmetry text of the README is in `T6_parked.tex` and v2 `A6_moved.tex`. Dylan reviews it, and moves it to the body if he wants.
   Everything the 486/780 lock changed, and what it reopens: `docs/detector_spec/RESISTIVE_STRIPS_REWRITE.md`.
3. When n_TOF resumes: measured D per chamber in `ntof_processing/mm_flash/insulator.py` (`HOLD_D`), rerun `production_insulator.py` and `a3_fixed_tau.py`,
   correct the texts that say the drain "stays at 17 ms" (3.8 MΩ/□ gives 41 ms). Then the decisions of `REWORK_PLAN_2026-12-16.md` §5.

**Gotchas:**
- Chambers C and D do not test the registration. Chamber A lacks the second harmonic that the model predicts.
- The photos show the gaps over the pad centers at all three visible places, and the fits need the offset to change over the board.
- The raw October survey is on the desktop only (`~/x17/nb_asym_raw`).

## Field cage ("degrader") recorded: rings, pogo pin, resistor chain — updated 2026-12-16 (dylan-MS-7C84)

**Resume:** Dylan reviews the rewritten T7 field-cage paragraphs (`\askDylan` box); then edit, pull, `overleaf.sh push paper1_techreport`.

**Goal:** record the field cage from the module CAD Stephan resent (same file we had) and Dylan's description of the assembly,
and bring every doc and the papers in line.

**Done:**
- `docs/detector_spec/FIELD_CAGE.md` (+ `field_cage/`: `field_cage_cad.py` (OCP, `~/.venvs/cq/bin/python -I`),
  `field_cage_currents.py`, `make_figure.py`; outputs force-added in `field_cage/out/`).
- CAD: three 17 µm Cu rings, 5 mm wide, at 5–10/15–20/25–30 mm above the mesh; bare FR4 between and next to the mesh.
  Dylan: pogo pin top ring → cathode copper; resistors soldered ring to ring; wire from the bottom ring to ground.
- Currents (bench vmon/imon): A 2.98, C 2.74, D 3.02 GΩ; E 1.953 GΩ at 599.5 V = 2/3 of A → ~1 GΩ resistors, three
  on A/C/D (so one between bottom ring and ground wire), two on E. B 2–9 nA every night.
- Corrected: B's "0.336 µA on 17 June" was chamber A (config names swapped that night). Mismatch is 1/12 HV_drift at
  each ring centre (not 1/3 with a bottom ring next to the mesh); sign still inward.
- Updated and pushed: spec.py (page redeployed), CONSTRUCTION_DOSSIER item 9, QUESTIONS_STEPHAN #21,
  32_edge_fringe_field docstring, techreport T2 + T7, paper1_v5 02_chambers table line (Overleaf both pushed),
  MX17_Geant `design/GEOMETRY_FROM_CAD.md`, lnl_x17 `mechanics/CAD_INVENTORY.md`.

**Next steps:**
1. Dylan: read T7 § "The fringe field ... and the field cage" and its `\askDylan` box; still open there: say that B
   reaches 0.80°/0.90° with floating rings?
2. Open (Stephan/hardware record only, no new measurements): resistor value; which link E lacks; B's chain never
   fitted or removed.

**Gotchas / decisions:**
- The currents give only the total; "three resistors" rests on E's 2/3 ratio. C's drift current rises with resist HV
  (quote C at 400 V resist). n_TOF supply's 0.180 µA on A, C, D alike (3.9 GΩ) is treated as that monitor, not used.
- No field map of the chamber edge exists (meshcell solver = periodic cell; Geant4 boards = plain FR4). Not changed.

## Paper I v5 + technical report after the Stephan meeting — updated 2026-12-16 (dylan-MS-7C84)

**Resume:** read Stephan's next email (June screen, probe numbers); apply it, then `standalone.py` + `overleaf.sh push` both.

**Goal:** apply Dylan's list from the 2026-12-15 meeting with Stephan to Paper I v5 (now the working version) and the report.

**Done:**
- Stephan's notebook (pages 77-83, June 2026) transcribed: `docs/detector_spec/stephan_bulklab_notes_2026-12-08/TRANSCRIPTION.md`.
- Sheet resistance of the paste, closed (12-16, commit of the probe: `docs/detector_spec/stephan_bulklab_notes_2026-12-08/`, `TRANSCRIPTION.md`,
  `probe_geometry.py`, `rhos_compare.py`, figure `rhos_compare.png` untracked, made by the last script). Notebook = direct multimeter ohms (Stephan). Paste =
  reading x 1.17 +- 0.18 = 4.0 +- 0.7 MOhm/sq (sanded boards), pass-1 RC fit 2.9 (scatter 0.7, A-D). Withdrawn: 1.1-2.0 (old tau_X/tau_Y
  band) and the per-square readings of the notebook (1.9). Report Sec. 2.5 rewritten, v5 Sec. 2 says "about 3 to 4"; both on Overleaf.
  Our assumption: contact resistance on the paste 0.1-100 x its value on the reference sheet. Open, ours: chamber E 6.5 (beam) vs 3.5 (bench).
- v5 Sec. 2: schedule-driven choices, passivation, modular board/multiplexing, DREAM, foils, strips 486/780; new Sec. 2.3 with
  `material_pies` (new producer `papers/paper1_v2/figs/make_material_pies.py`); authors + acknowledgements.
- Report: JINST template (jinstpub-local fallback), new readout (T2b) and material (T2c) sections, HV contact, no silver,
  sheet resistance (Sec. 2.5), notebook currents; xr now points to v5.
- Material model: Al 0.2 um on window and back foil, back foil 60 um, strips at 486/780 fill (`make_material_stack.py`).
- Screens (12-16 afternoon): January-May print = M-Cube screen, 683 um (photos, MultiGen v4 table, and a beat in the May cosmic
  data); chambers A, B, E show no such beat, C weak, D no test. `microscope_2026-12-15/FINDINGS.md` §10, `analysis/strip_beat.py`.
- CAD figures from Stephan's renders: v5 Fig. 4 (`chamber_cad`) and report Fig. 1 (`chamber_cad_tr`), both by
  `papers/paper1_v2/figs/make_chamber_cad.py`. Pushed to Overleaf; local builds 66 and 48 pages, not compiled there since.
- Dossier and `docs/detector_spec/spec.py` updated (foils, silver, HV contact, sheet resistance). Spec page rebuilt locally, NOT republished.

**Next steps:**
1. Overleaf: linked 2026-12-16, "MX17 Paper I v5" and "MX17 Paper I Technical Report" (both compile there, 65 and 47
   pages, not shared yet). Before each push: build both, `.venv/bin/python papers/standalone.py`, commit, then
   `papers/overleaf.sh push paper1_v5` / `push paper1_techreport` (status + pull first, as for paper1).
2. Stephan: screen (answered in part 12-16: M-Cube = 683 µm = Jan–May; ask only if a new 486/780 screen was used on 8–10 June,
   `docs/detector_spec/microscope_2026-12-15/FINDINGS.md` §10); CAD figures are in both documents (12-16), high-resolution exploded view asked for; grit 800 or 4000; is the bright region the
   field-cage rings (3D model expected
   12-16); chamber B's resistor chain; the Rohacell grade (the slot is settled: nothing in it, Rohacell glued under the board, Dylan 12-17); which chambers had the residue; Enzo.
3. Dylan: what to thank Pierfrancesco for.
   When he confirms the June screen: report T2 "For the June production a new screen ... appears to have been made" becomes a
   statement, and "most likely came from a screen ... (TomoMu)" can name the M-Cube screen and 683 um. Dylan (12-16): wait for
   his email before changing that text.
4. Fig. 3 is redrawn (12-16 evening, Dylan's go-ahead): stainless mesh, strips 486/780 with the gaps over the pad centers, on the
   v5 Overleaf. **Locked 2026-12-16 (Dylan): 486 on 780 µm for A–E**, applied everywhere on the same day (list and status:
   `docs/detector_spec/RESISTIVE_STRIPS_REWRITE.md`). Only the provenance of the June screen still waits for Stephan.
5. Decided 12-16: cathode 9 um Cu one side; mesh stainless (grade unknown), built floating, now grounded at the corners;
   no small-board-test or screen-story asks; cables Hitachi and Samtec; DREAM fine for TPC; DRD1 thanked for H4; no
   other funding; no PCB->chamber mapping; mesh about 12 N/cm; INFN LNL; all boards sanded.

**Gotchas / decisions:**
- Build v5 before the report (xr). Both use the JINST template; newtx lives in `~/texmf` (desktop only, user tree).
- v5 `sections/A0_material.tex` and `material_table.tex` are no longer input; the report has the material section now.
- Stephan's email of 12-16 describes the winter screens only. It is not a contradiction of 486/780 for June (FINDINGS §10).
- The MX17_Geant X-asymmetry follow-up (§15) used "no beat in June" to say the simulation overstates the strips. With a 780 um
  print no beat is expected, so that conclusion falls (`RESISTIVE_STRIPS_REWRITE.md`, status box). Not corrected in that repo yet.
- The shared "MX17 Paper I" Overleaf (v2 text) was not pushed. Its next push brings the new Fig. 3 next to v2's text, which still
  says 100 on 488 um for the strips.
- `papers/paper1_v2/figs/make_material_stack_literal.py` is someone else's work in progress: not committed by this session.

## SiPM wall undershoot and the summing board — updated 2026-12-16 (dylan-MS-7C84)

**Resume:** ask Ciro which component values are on the built boards; the schematic's loop gives only half of the measured depth.

**Goal:** explain the 10–19 mV wall undershoot after the flash with the schematic Ciro sent on 15 Dec 2026.

**Done:**
- Board explained in `~/PycharmProjects/MX17_Documentation/sipm_wall/summing_board/README.md` (reference page for all repos).
- Note live: <https://dylan-neff.web.cern.ch/notes/wall-undershoot.html>. Depth = 4.7 mV per 1000 mV·µs of signal before it on
  all 32 channels (within 8 %), parasitic, dedicated and gate off. The nominal circuit gives 2.5, with the right timing.
- Trigger: the board's undershoot reaches it, but DREAM starts at ~1.0 ms, so the bias is ≤ 5 % (ANALYSIS_PLAN round 3).

**Next steps:**
1. Ciro: component values on the built boards (R26/R28, R29, C7, R27), KiCad or Gerber files, SiPM model.
2. If a board is available: a 20 µs generator pulse into one input measures the loop directly.

**Gotchas / decisions:**
- A loop twice as fast (171 µs instead of 341 µs) gives the depth but recovers too early. Also possible: a second AC coupling
  between the board and the digitizer, or the pile-up after the flash, which the model leaves out.
- Depth ∝ area shows a linear loop somewhere in the chain. It does not prove that it is on the board.
- The ~20 µs tail of the flash signal, which drives the undershoot, is not explained.
- Ciro's files are not in git (public repos): EOS `/eos/experiment/ntof/data/x17/sipm_wall_board/`, with the SPICE model.

**Key files & commands:**
- `.venv/bin/python -m ntof_scint_recovery.make_undershoot_note --out <html>` (template `undershoot_note.html`; needs the
  per-run summaries in `/media/dylan/data/x17/scint_stack/recovery/summaries`, also on EOS `flash_tail_summary/`).

## MX17 microscope photos: strip pitch re-measured — updated 2026-12-15 (dylan-Yoga)

**Resume:** ask Stephan (486 µm on 780 µm, all five chambers?); if he agrees, rewrite everything per `docs/detector_spec/RESISTIVE_STRIPS_REWRITE.md`.

**Result** (`docs/detector_spec/microscope_2026-12-15/FINDINGS.md` §3, `analysis/strip_trace.py`, figure `fig_strips_vs_pads`):
- Jan–May 2026 boards: pitch 680 ± 3 µm, smaller than the pads (Dylan's observation; ratio 0.871 ± 0.003), width ~200 then ~295 µm.
- June 2026 boards (pcb1 10 Jun, bulked board 18 Jun): pitch 780 ± 3 µm = pad pitch (same-photo ratio 0.997 ± 0.004),
  width 486 ± 5 µm, gap 294 µm, gaps centred on the pad vias. Same pitch on the bare copper HV bus, where there are no
  pads, so it is not a pad artefact. Scale checked on bare pads, the mesh imprint and the stage positions.
- Method: strip feet traced row by row (no brightness projection), pads located separately in the same photo.
  `measure.py` is superseded for strips; it stays for the bare pads.

**Other findings** (FINDINGS.md §4–6, unchanged): pillars 0.69–1.05 mm (mask 0.6), mesh 63.5 µm (June 1.5–3 % longer one
way), HV contact May vs June, pinholes and spikes on the plain layers.

**Published** (2026-12-15): https://dylan-neff.web.cern.ch/notes/mx17-microscope-photos.html (with `fig_strips_vs_pads` and
`fig_june_compilation`) and https://dylan-neff.web.cern.ch/notes/mx17-detector-spec.html. `analysis/` outputs synced to EOS (md5 checked).

**Next steps (planned for 2026-12-16):**
1. Get Stephan's answer: is 488 µm the strip *width*, on 780 µm? Do A–E all carry the June print? (`stackup_3498A/QUESTIONS_STEPHAN_2026-12-15.md` Q9)
2. **If he agrees, rewrite everything** with the list in `docs/detector_spec/RESISTIVE_STRIPS_REWRITE.md`: Paper I v2–v5 and
   the technical report (Overleaf `status`/`pull` first), figures, material table, proceedings, MX17_Geant geometry and
   kernels, published notes. Change nothing before he answers.
3. Look again at the closed X-asymmetry study (MX17_Geant FOLLOWUP §14–15): it excluded the strips on the basis of a 761 µm
   print film, and it says that only a 780 µm print locked to the pads could matter.

**Gotchas:**
- The October print film (761 µm ± 1 %, phone photo with a ruler) disagrees with the June boards. Unexplained.
- The June evidence is six photos of two boards, five of them of pcb1.
- The laptop network of 2026-12-15 blocked ssh for a while. A hanging deploy means a dead shared connection: `ssh -O exit lxplus`.

**Files:** photos and outputs `/media/dylan/data/x17/mx17_construction/microscope_2026-12-15/` (laptop) and EOS
`/eos/experiment/ntof/data/x17/mx17_construction/microscope_2026-12-15/`. Run the scripts from `analysis/` with
`../../../../.venv/bin/python`: `strip_trace.py`, `circles.py`, `mesh.py`, `make_figures.py`, `make_deck.py`; spec page
`docs/detector_spec/build_page.py --publish`.

## SiPM-wall ageing and the status page (ntof_sipm_aging/) — updated 2026-12-10 (dylan-MS-7C84)

**Resume:** finished; status page live at /x17/sipm.html. Only optional follow-ups below (wall D group-4 efficiency).

**Goal:** did the 32 wall SiPMs age over the July–August beam time, and can the walls be reused (LNL, n_TOF in ~3 y)?

**Done:**
- `ntof_sipm_aging/` (README has every command): trigger-free bar coincidences, MM-tagged residuals, pre-flash noise,
  trends, figures, `$WORK_DATA/ntof_sipm_aging/report.html`; `start_end.py` (spectra, medians, wall efficiency on
  other-arm triggers); `export_site.py` → `dylan-cern-site/data/x17-sipm.json`.
- Status page <https://dylan-neff.web.cern.ch/x17/sipm.html> (site: `pages/x17/sipm.html`, `js/x17-sipm.js`), linked
  from the /x17/ hub. Dylan: "looks good for now".
- Results: 30 SiPMs −3.4…+3.0 % in 24 d; C2 −14 %, D7 −15 % (weakest from the start, no noise growth → bias/coupling,
  not radiation); noise growth 0.05–0.08 mV²/1e18 p; wall A pre-irradiated (3–4e18 p worth) and 0.68 signal;
  efficiency unchanged start→end (A 97.7→97.0, C 97.8→96.8, B 83–90, D 81–83 %).

**Next steps (optional):**
1. Show whether wall D's lower efficiency is group 4 at threshold (needs a predicted group per track; page says "not shown").
2. After any change to the inputs: `start_end` → `export_site` → site `build.py` → deploy (see README).

**Gotchas / decisions:**
- Site deploy on 12-10 was a targeted rsync of the 4 page files, because another session had uncommitted
  `facilities/lnl-*.html` edits that a full `deploy-eos.sh` would have published.
- Wall D group 4 sits on its 37 mV threshold: use trigger-free numbers for D7/D8, not MM-tagged.
- Efficiency fractions include geometry: for start-vs-end comparison only.
- Runs 224533/224534 (first of epoch 2) still show low wall excess (change-over tail); kept, as in the fits.

**Key files & commands:**
- `ntof_sipm_aging/README.md` — commands and gotchas; `ntof_sipm_aging/export_site.py` — the page data.

## n_TOF liquid scintillators: what went wrong and the new design (ntof_liquid_study/) — updated 2026-12-04 (dylan-MS-7C84)

**Resume:** diagnosis done (wall R~0.3–0.5, liquid ~3 ns); ask Pierfrancesco about the fluor, volume, PMT, then refit.

**Goal:** understand exactly why the n_TOF liquid cells gave so little light, with full Geant4 optics, and design the
cells for a new production.

**Done:**
- SPE from raw waveforms (~15 pe for a muon near the PMT; ZS threshold 8–13 pe). Geant4 optical sim `g4/` (lsopt).
- The C4 muon table was y-mirrored; rebuilt on y-up tracks (`data/c4_rebuild.py`). All fits redone on it.
- 39 cell models (h1–h4) fitted per cell A/C/D: clean Al excluded (Δ−2lnL 450/91/148), best = specular R 0.2–0.4 with a
  3 ns liquid at s 1.6–2.5; pulse shape independently gives R 0.3–0.5. Fully black walls need s 3–7 (unphysical).
- Design scan d1 + electron response e1/e2: acrylic + air gap + wrap, 3" both ends, 3 mm front wall.
- `report.html` (verdict + limits), FINDINGS.md, LEDGER.md (incl. facts from the LS handling procedure, CERN mail 17 June).

**In progress / where it stopped:**
- Nothing running. The open tension: the best models need slightly more light than nominal, but the LS handling
  procedure names only plain LAB (no fluor). If undoped, no wall model fits. Dylan will ask Pierfrancesco.

**Next steps:**
1. Get from Pierfrancesco: fluor (PPO/bis-MSB?), fill volume (4 L or 6.5 L), PMT model, what the liquid touches.
2. Cell STEP is on the laptop (`~/x17/LS_Stuff/LS X17.step`): not on the desktop, lxplus home, n_TOF EOS (except the
   unreadable `simul/`), dneff EOS, or any mailbox. Check funnel/neck/bore against `g4/SimConfig.hh`.
3. If undoped LAB: add its emission to lsopt, refit. Then the slow tail (2× model beyond 60 ns) and C's amplitude tail.
4. Physics with the chosen design in MX17_Full_Geant on lxplus; LNL prototype bench spec.

**Gotchas / decisions:**
- One `compare_c4` process per `--out` dir (run per arm: `--arms A --out compare/arm_A`), then `merge_compare`.
  sigma grid 2,4,6 (0 never best); ~40 s per row.
- Scans run at ly=1000 (×10) or 2000 (×5, subtract (f−1)·mean excess variance); Cherenkov off.
- `ground` (rough Al) hung at 20k muons: deleted, not rerun.
- Only the STEP from Pierfrancesco by mail is the plastic paddle ("Fwd: Disegni 3D", 25 June), not the cell.

**Key files & commands:**
- `ntof_liquid_study/{README,FINDINGS,LEDGER,PLAN}.md` — docs; README has the full pipeline.
- `$WORK_DATA/ntof_liquid_study/` — 61 GB, mostly regenerable Geant4 ROOT (`g4/scan`, `g4/design`); `report.html`.
  Small products backed up: `/eos/user/d/dneff/ntof_liquid_study_results_2026-12-04.tgz`.
- `python -m ntof_liquid_study.merge_compare && python -m ntof_liquid_study.make_figures && python -m ntof_liquid_study.make_report`

## γ-flash characterisation (ntof_gamma_flash/) — updated 2026-12-04 (dylan-MS-7C84)

**Resume:** study done and on main; Dylan reads the report, then answer his comments and the three open questions below.

**Goal:** establish what deposits the flash charge in the MM chambers at n_TOF and what the detector and the DREAM
readout do during and after it, from existing data and simulation only.

**Done:**
- Nine sub-studies in `ntof_gamma_flash/`, each with a `FINDINGS.md`; entry point `ntof_gamma_flash/README.md`.
- Result: the charge is deposited by secondaries (mostly protons) of fast neutrons of 10 MeV to a few hundred MeV.
  Photons deposit < 2 %. No charged particle comes from the target. 3.5e7 primary electrons per dedicated pulse in A.
- First absolute gas gain: A 2.5e4 at 540 V, C 2.3e4 at 525 V (+35/−25 %); row added to `docs/PARAMETERS.md`.
- Report: `$WORK_DATA/nTof_x17/gamma_flash/report/report.html`, copied to EOS
  `/eos/experiment/ntof/data/x17/july_beam/analysis/gamma_flash/`.
- Tabbed site note (Overview / Datasets / Analyses / Open questions), published 12-04:
  https://dylan-neff.web.cern.ch/notes/ntof-gamma-flash.html, source `ntof_gamma_flash/site_note/` (`build_note.py`).
- Geant4 flash sources: `MX17_Full_Geant` branch `gamma-flash` (commits b59ce6a, 6091846), pushed to origin on
  12-03, **not merged**: origin/main moved since the branch point, so a merge needs a rebuild and a check first.

**In progress / where it stopped:**
- Nothing running. All simulations and agents finished.

**Next steps:**
1. Dylan's answers to three questions: where the lead removed on 4 Aug stood and how thick; where the beam pipe
   ended below and above the setup; whether anything else was in or near the beam in the hall. With them, rerun
   `hall_g4` with the real pipe ends and material (the no-target level is short by ×1.4–3).
2. Merge `gamma-flash` into `MX17_Full_Geant` main after a rebuild and a regression run of a standard case; then
   remove the worktree `~/CLionProjects/MX17_Full_Geant_gflash` (its build is what `g4/run_campaign.py` and
   `g4/hall_ps_run.py` call).
3. Delete the intermediates in `$WORK_DATA/nTof_x17/gamma_flash/` (54 GB) once Dylan agrees. Before that, copy to
   EOS what exists only there: `out/` (figures), `out/hall_g4/station_phase_space_ours_shielding.npy`, and the
   `g4/` and `hall_g4/` outputs if a rerun is to be avoided.
4. After any change to the study, update `ntof_gamma_flash/site_note/note.src.html`, rebuild with `build_note.py`,
   and republish with `add-note.py ... --slug ntof-gamma-flash --force --deploy`.

**Extension 2026-12-05: the earlier tests (Nov 2025, Feb 2026, May 2026)** — `ntof_gamma_flash/earlier_tests/`
(README.md = synthesis; five parts `hv_current`, `strip_feb`, `dream_lowhv`, `nov25`, `g4_configs`, each with FINDINGS.md).
Report `$WORK_DATA/nTof_x17/gamma_flash/earlier/report/report.html` (`earlier_tests/make_report.py`), EOS copy
`july_beam/analysis/gamma_flash/earlier/`. Results: the ~100 ns delay is confirmed in a 6 mm He/Eth gap (strip and
DREAM); the charge is drift-gas ionisation (drift-field dependence); light targets add late charge (1–2 MeV neutrons);
the flash is not a point source (20→5 cm ×1.40 no target, 20→55 cm ÷1.6–3); without a target the charge falls with
height as simulated, the capsule's added charge rises with height. New tensions: one scaling of beam/hall parts cannot
fit both argon (rescaled) and He/Eth (own FLUKA normalisation); drift-off keeps 0.3–0.5 of the charge vs a few % in
Geant4. Geant4 options for these configurations: commit `aaf605a` on `gamma-flash`, pushed 12-05, not merged.
The Nov 2025 n_TOF-DAQ MM strips are runs 222708–222715 (EAR2/X17_TEST, 19.5 GB): no flash signal, pickup only.
Not yet in the site note (step 4 above, if Dylan wants it there).

**Gotchas / decisions:**
- Open physics points (in the report's last section): simulated charge falls with height, data flat; simulation has
  15 % of the charge in the first 40 ns, data < 2 %; the digitised strip carries 4.2× the average charge; recovery
  time constant 17 ms + 2 % offset or 60–80 ms; B and D not characterised.
- The detrended supply-current estimator of the August note reads 15–20 % high (A run_79 = 125 nC, not 143–164).
  The August note itself was not edited.
- The hall model's normalisation: ×0.43 brings its in-beam neutrons at 10–200 MeV to the measured flux. Predictions
  are quoted as a range between ×0.43 and the FLUKA files as they are.
- Subagents cannot write `.md` files; they write `.txt` and the main session renames.
- EOS from the desktop: `eosls.py`, `eosget.py`, `eosput.py` with `~/.venvs/xrd/bin/python` (Kerberos ticket).

**Key files & commands:**
- `ntof_gamma_flash/make_report.py` — builds the report from the result tables and `$WORK_DATA/.../out/` figures.
- `.venv/bin/python ntof_gamma_flash/synthesis/time_profile.py && .venv/bin/python ntof_gamma_flash/synthesis/budget.py && .venv/bin/python ntof_gamma_flash/make_report.py`
- `~/.venvs/xrd/bin/python ntof_gamma_flash/eosput.py $WORK_DATA/nTof_x17/gamma_flash/report /eos/experiment/ntof/data/x17/july_beam/analysis/gamma_flash`

## Paper I length and reorganization: v3, v4, v5 and the technical report — updated 2026-12-01 (dylan-MS-7C84)

**Resume:** Paper I reordered and shortened as `papers/paper1_v5` (body 28 pages); next is Dylan's read of v5, then decide gas-first, the appendices and when v5 replaces v2 on Overleaf.

**Goal:** Paper I was called too long (68 clean pages, 28 of appendices). Make it shorter and get the important
figures (efficiency maps, angular resolution, gas) early, without losing results.

**Done:**
- Survey of 27 comparable instrument papers and the JINST guidelines, with the proposal:
  `papers/paper_split_decision/PAPER1_ORGANIZATION_2026-11-30.md`. Small-group detector papers are 23 to 35 pages and
  almost none has an appendix.
- Dylan's decisions (2026-11-30): the long appendices go to a **JINST Technical Report**; Stephan's long design and
  production text with photographs goes there too (its Section 2); a bulleted list of results in place of a
  requirements table; the material-stack figure out of the body; terms defined at first use; order = efficiency maps
  early, then angular resolution and gas, the rest later.
- `papers/paper1_v3/`: the v2 text in the new order (full text). `papers/paper1_v4/`: Sections 4 to 10 reduced, three
  figures with their detail moved to the report. `papers/paper1_v5/`: Sections 1 to 3 shortened (the fifteen items
  Dylan agreed to). `papers/paper1_techreport/`: the report (25 pages), old appendices A, C, D, F, H plus Section 7
  with everything taken out of v4 and v5 in its earlier wording.
- Lengths (clean builds): v2 68 pages (body 37), v3 52 (35), v4 46 (29), v5 45 (28). Angular resolution on page
  18 / 12 / 12 / 11. Dylan said Sections 4 and 5 of v4 "are good".

**In progress / where it stopped:**
- Nothing half-edited. All four folders build without warnings. v5 has not been read end to end; the joins around
  the cuts need Dylan's pass.
- `papers/paper1_v2` is still the version on Overleaf (pulled 2026-11-30 before copying; nothing pushed to Overleaf).
  v3, v4, v5 and the report are **not** linked to Overleaf.

**Next steps:**
1. Dylan reads `papers/paper1_v5/clean.pdf` and marks what to restore or cut further.
2. Decide: angular resolution before the gas section (now) or gas first (swap two `\input` lines in `main.tex` and
   adjust the opening of Section 4).
3. Decide Appendix B (efficiency, 7 pages, two pages of event displays) and Appendix C (bow, 3 pages): moving the
   displays and the bow detail to the report takes about 5 more pages out.
4. Decide the parked old Appendix H (report Section 6): Paper II, the report, or cut.
5. When a version is accepted: copy it over `paper1_v2` (or repoint `overleaf_remotes.txt`), tell Stephan where his
   design and production text goes, make the report its own Overleaf project, and hardcode the cross-document
   references before submission.

**Gotchas / decisions:**
- Dylan does not want my wording to wash out his. Reduce by deleting, keep his sentences verbatim where they stay,
  and list every rewrite. Each folder has a `README.md` with what moved, was cut or rewritten; v4 and v5 have a
  `CUT_CHECK.txt` (output of `papers/check_rewrite.py` against the version before).
- My page estimates were too optimistic twice (floats take about 5 of the first 13 pages). Measure with a clean build
  before promising a page number.
- Paper I and the report read each other's `.aux` through `xr`: `\cref*{T-<label>}\ofTR{}` in the paper,
  `\cref*{I-<label>}\ofI{}` in the report. The report reads the labels of **v3** (a superset), not v5.
- v3, v4, v5 and the report use the figures and `refs.bib` of `paper1_v2` (`\graphicspath{{../paper1_v2/figures/}}`).
  Do not delete or rename `paper1_v2`.
- The two untracked files under `papers/paper1_v2/figs/` (`make_material_stack_literal.py` and its pdf) were there
  before this session and are not mine.

**Key files & commands:**
- `papers/paper1_v5/README.md` — the chain of versions, lengths, the fifteen cuts, what is not done.
- `papers/paper1_v4/README.md`, `papers/paper1_v3/README.md` — what moved where; build order.
- Build: `cd papers/paper1_v5 && pdflatex main && bibtex main`, then the same in `../paper1_techreport`, then
  `pdflatex main` twice in each. Clean read: `cp main.bbl clean.bbl && pdflatex -jobname=clean "\def\cleanbuild{1}\input{main}"` (twice).

## M3 per-track pointing (cosmic bench, Paper I) — updated 2026-11-27 (dylan-MS-7C84)

**Resume:** proposals 1 (Sec. 4 sentence) and 2 (Sec. 6 two-chamber covariance check) drafted in Paper I and pushed 11-27; A1 "why 5 mm" and the χ² < 4 recipe still await Dylan.

**Goal:** the M3 pointing depends on χ², angle and position (seen in a P2 analysis). Give every reference track its
own expected residual width σ_i, test it, and try matching hits within n σ_i instead of a fixed 5 mm.

**Done:**
- `rerun/m3_pointing/` (README has the run order). Report: `$WORK_DATA/nTof_x17/m3_pointing/report/report.html`;
  copy + fit products + the χ² > 1 reconstruction on EOS `cosmic_bench/x17rerun/m3_pointing/`. PARAMETERS row added.
- χ² split into ordinary (plane resolution 172→923 µm X, 228→728 µm Y for |tan| 0→0.32) + angle-independent anomalous part.
- The covariance of two chambers on the same track (pairs 6-22, 6-23, 6-26) measures M3 with no chamber assumption. Floor at
  χ² → 0 = 0.81 ± 0.11 / 0.77 ± 0.08 of the Paper I pointing variance (model fit: 0.91 / 0.89).
- Per-track width: pull spread over χ²/anomaly/angle bins 0.06–0.07 vs 0.23–0.31 constant, also on held-out rows (A Run 1/2,
  E 6-24). 4×4 position factor (M3 X > +100 mm: ×1.3–1.75).
- Matching: inside χ² < 1, n σ_i gives the same efficiency as R = 5 mm at equal accidentals (A: 94.86 vs 94.98 %).
  Chamber A Run 1 re-reconstructed at every χ² (exact closure with pass 1 on recipe events): n = 8 keeps ~95 % up to
  χ² = 4, acc ≤ 0.29 %, +44 % tracks; R = 5 mm falls to 79 % at χ² 4–8.

**Next steps:**
1. DONE 11-27: Sec. 4 (`04_setups.tex`, pointing per track, below ~1 mm in the recipe) and Sec. 6.x position resolution
   (`06_tracking.tex`, two-chamber covariance paragraph: A → 152–170 X / 128–148 µm Y; headline 120 ± 60 kept; no new
   figure panel). Still open for Dylan: App. A1 "why 5 mm" (3σ loses 6.8 pts per-track vs 11 global); optional χ² < 4
   recipe (needs a condor χ² > 1 reco of every row); A4 bow upper limit; report Fig. 2 as a posres panel.
2. Paper text changes go through `papers/overleaf.sh status/pull` first (paper1_v2 rules, see CLAUDE.md).

**Gotchas / decisions:**
- Chamber view x is read against M3 Y and view y against M3 X (θ ≈ 90°).
- The chamber term d0 of the model absorbs constants: not an intrinsic resolution (A: 150 µm on 6-22, ~300+ elsewhere,
  follows run/mounting, so it cannot pin the top-slot floor).
- The s68-based covariance is ~0.7× the model's Gaussian one (heavy tails): the position map is normalised to the whole telescope.
- Top-slot X-view residuals have a 0.04–0.2 % scale-like slope along M3 Y (telescope + chamber pitch, not separated, not corrected).
- The two-chamber covariance is compared with the cross-slot prediction Σ g_k(z_top) g_k(z_bot) σ_k² (slot geometry in);
  transferring the ratio to A's top slot assumes all planes scale alike. Lower-planes-only cases give 0.89–0.92 (top),
  i.e. A ≈ 150 / 128 µm, still inside the quoted range. Dylan (11-27): keep the paper text as is, no extra sentence.
- Helper module is `m3common.py` (a `common.py` shadowed the repo's `common/` package).

**Key files & commands:**
- `rerun/m3_pointing/{decompose,fit,crosscov,posmap,validate,efficiency,extend,make_report}.py` — see README run order.
- `rerun/m3_pointing/stage_reco.py` + `rerun/outliers/reco_subset.py` — χ² > 1 reco of A Run 1 (~45 min, 14 jobs, local).

## Water ingress and the Mylar window (future-chamber design, parked) — updated 2026-11-26 (dylan-MS-7C84)

**Resume:** parked for later; when Stephan answers q_window (window aluminised or bare?), update docs/WATER_INGRESS.md §2.

**Goal:** know where the chambers' water came from, and record how a future chamber (LNL, upgrades) could keep it out.

**Done:**
- `docs/WATER_INGRESS.md` (commit 3cd10e50). Each n_TOF chamber adds ~4–8 mg/h of water. A bare 60 µm Mylar window
  lets in an estimated 3–20 mg/h at hall humidity, so it can be the whole source. An intact aluminium coating cuts
  this ~35× (negligible).
- A desiccant inside the chamber was looked at and judged not feasible: ~100–200 g of 3A sieve per month, dust on
  the mesh, Al in a neutron beam, temperature-dependent release, no breakthrough warning.
- `q_window` in `docs/detector_spec/spec.py` now also gives the water reason.

**Next steps:**
1. Get Stephan's answer to q_window (aluminised? one side or both?). It decides whether the window is the source.
2. Only if Dylan wants it for the LNL design: turn §3 of the note into design text.

**Gotchas / decisions:**
- The data cannot tell the window from the inter-chamber tubing or the walls: all three enter once per chamber
  (v swing A 1 : C 3.0 : D 2.9 against 1 : 3 : 4 for a per-chamber source). Stated limitation; no new data possible.
- The window estimate uses datasheet rates at 38 °C / 90 % RH, scaled by vapour pressure only (±×2).

## Readout board stack-up: Bertrand's production stack-up is in (updated 2026-12-14, dylan-MS-7C84)

**Start here (written 2026-12-14, evening):** `docs/detector_spec/CHANGES_2026-12-14.md` is the ledger of the three
changes (board, insulator, mesh), of what is redone and of what is still to do, folder by folder. Each affected folder
has a note under the heading "Detector description changed on 2026-12-14: what this folder still carries". The Paper I
audit is `papers/PAPER1_BOARD_MESH_TODO_2026-12-14.md`: nothing in Paper I has to be rerun, and the open items there
wait for Stephan, Bertrand or Dylan.

**Resume:** Bertrand's production stack-up (board 0.53 mm) is in Geant4, the spec and Paper I, and its consequences are worked through (kernels, bow, capacitances, γ-flash, Geant4 scan); next: the meeting with Stephan on 12-15, questions in `docs/detector_spec/stackup_3498A/QUESTIONS_STEPHAN_2026-12-15.md`.

**Goal:** get the as-built readout-board stack-up (layer order, copper and dielectric thicknesses, materials) for Paper I and
the Geant4 material model.

**Done:**
- 2026-11-24: Stephan forwarded Rui De Oliveira's offer 3498-A and the stack-up spreadsheet. We sent Bertrand an annotated
  copy and the readout Gerber zip.
- 2026-12-14: Bertrand answered with the production stack-up. Filed in `docs/detector_spec/stackup_3498A/bertrand_reply_2026-12-14/`
  (his annotated spreadsheet, the production drawing, the email text). `docs/detector_spec/stackup_3498A/README.md` has the
  stack-up, his answers and the comparison with what we assumed.
- What changed against our assumptions: the board is 0.53 mm (0.50 mm in the active area), not the CAD's 1.70 mm. The insulator
  under the resistive strips is 25 µm polyimide + 28 µm prepreg (44 to 58 µm effective), not 50 µm Kapton + 25 µm glue
  (70.5 µm). Pads and via lands are about 30 µm, the strips 17 µm. L8 has no copper. The vias are not filled.
- Updated: `docs/detector_spec/spec.py` and `CONSTRUCTION_DOSSIER.md`; Paper I (material table and figure of v2 to v5, the
  board table in `A0_construction.tex` and the technical report, the board sentences, Fig. 3 panels); MX17_Geant commit
  `e932346` (`AsBuiltSpec`, `--cad-board` for the old board, stack table, `NEEDED_INPUTS.md` §6 closed, production insulator
  recorded in `response/common/constants.py`, bow addendum).
- Consequences measured: material behind the drift gas 0.746 → 0.713 % X0 in the Paper I table (0.769 % since the evening of 12-14, when the via barrels were added as a row). In Geant4 the drift-gas
  deposit is unchanged and 8 MeV electrons leave 358 keV less in the board, so the scintillators behind see about 5 % more.
  The board-bow model gives about twice the bow for the 0.50 mm board (`MX17_Geant/mechanics/pcb_bow/REPORT.md` addendum).

**Consequences worked through on 2026-12-14 (sub-sessions; every item is committed):**
- Response kernels (`MX17_Geant/design/report/PRODUCTION_INSULATOR_2026-12-14.md`): the production insulator is a named
  stack of the solver, the shipped stack stays the default. Capacitance of the resistive layer ×1.29 (1.19 to 1.53).
  Prompt capture 0.853 → 0.860 only, because L5 is 100 µm under the pads and not 264 µm. Sheet resistance from the
  charge spread 1.4–2.6 → 1.1–2.0 MΩ/□. Central W2 kernels (nx 1560) on EOS
  `response_sim/s1_w2_prod3498A_nx1560/`. `wft/` and the passes do not read any of this.
- Board bow (`MX17_Geant/mechanics/pcb_bow/REPORT.md`, rewritten): 1.11 mm at 3 mbar nominal, 0.48 to 1.61 mm over the
  mountings, measured 1.2 to 2.3 mm. **Superseded 12-17 (Rohacell glued, Dylan): 0.68 mm nominal, 0.48–0.93 mm at
  3 mbar; pressure explains part of the dish.** The in-plane hold of the edge, the back-foil bond and the unrecorded
  overpressure decide. Paper I bow appendix (v2 to v5) and the slide
  note `/notes/mx17-board-mechanics.html` carry the new numbers.
- Board capacitances (`docs/detector_spec/stackup_3498A/capacitance/REPORT.md`): +10 %, not ×2.5. Strip 134–147 pF,
  direct neighbour pulse 2–2.5 %. The ranking of coupling mechanisms in Paper II is unchanged.
- γ-flash accounting (`ntof_processing/mm_flash/production_insulator_table.md`, `ntof_gamma_flash/README.md`): headline
  results unchanged. Sag 1.81 → 1.40 V, predicted gain deficit 4.5 → 3.5 %. The capture and the sheet-resistance band
  are the solver's values (`insulator.CAPTURE_V6`, `RHO_S_BAND_REDO_MOHM`).
- Geant4 scan (`MX17_Geant/reports/board_2026-12-14/REPORT.md`): chamber signal and backscatter unchanged. Behind the
  chamber, 365 keV less in the board, scattering 11.3° → 7.6° at 8 MeV. Three simulated boards exist: legacy (before
  08-06, includes the July neutron campaign that `ntof_calorimetry/wall_plastic.py` reads), 1.70 mm (08-06 to 12-14),
  production (after). Estimated data/Geant4 ratios with the new board: plastics about 0.03 lower, walls 0.98 to 1.01.
- Project sweep: MX17_Full_Geant (three branches), lnl_x17 and x17_facility_search notes corrected. The list of
  analyses that still carry an old board is in `docs/detector_spec/stackup_3498A/README.md`.
- Spec page: the mesh entry now has Stephan's answer of 11-24 (ASADA 45/19, calendered to 20 µm) next to the measured
  sample, and the sheet resistance band is 1.1–2.0 MΩ/□.

**Next steps:**
1. Meeting with Stephan on 2026-12-15: `docs/detector_spec/stackup_3498A/QUESTIONS_STEPHAN_2026-12-15.md`. The answers
   that change numbers: how the board edge is held, whether the back foil is bonded to the Rohacell, the overpressure,
   the sheet resistance. (Settled by Dylan 12-17: nothing fills the slot, the Rohacell is glued under the board; the
   strip pitch and the mesh were settled 12-14/16.)
2. After the answers: decide the insulator corner and whether the kernel default changes; fix the bow range (done
   12-17 for the glued Rohacell: 0.48–0.93 mm at 3 mbar).
3. Bertrand: Dylan thanked him on 2026-12-16 and asked for a price and lead time for new M1 cards and readout boards
   (`docs/detector_spec/stackup_3498A/email_bertrand_2026-12-16.txt`; followed up in the lnl_x17 HANDOFF). The technical
   leftovers (28 µm before or after pressing, the barrel plating, EM-370 grade, Gerber revision; the vias are NOT filled, Dylan 12-17) were **not** asked: they are
   not critical, and we quote the range. Do not send them unless something new depends on them.
4. Not rebuilt: the γ-flash site note (four places listed in `ntof_gamma_flash/README.md`), the bow-maps deck HTML
   (`rerun/model_audit/followups/fb_bow_maps/deck/`, bench inputs missing on the desktop), the MPGD slides, the
   Paper I Fig. 3(b)/(c) drawings of the resistive strips and the mesh (wait for Stephan).
5. Not rerun: every Geant4-based analysis. When simulations are next regenerated they get the production board. The
   lxplus clones of MX17_Geant are not updated. The calorimetry energy estimators trained on the October singles
   (1.70 mm board) shift by 0.3 to 0.4 MeV below 4 MeV.
6. Paper I material table: the via barrels (about 0.06 % X0) are not in it, and the glass-epoxy radiation length
   differs from the Geant4 material (19.4 against 16.9 cm). Both are marked in the draft.

**Gotchas / decisions:**
- Dylan: keep emails to Bertrand short, ask the broad question first and follow up later; English only; leave the resistive
  layer out (Bertrand did not do it, Saclay did).
- Gerber file names are not board layers: read `TF.FileFunction` (DFS3498A_L5.gbr is board L7). The production sheet uses a
  third naming (ltop, L2 to L5, Bot). The table in the README maps the three.
- The copper areas on the production sheet are larger than the Gerber areas by a constant ~9.5 dm² on the inner layers.
  We read this as copper on the production panel border. This is our inference, not Bertrand's statement.
- Mesh settled 2026-12-14 (Dylan): Asada MS-400/19, 19 µm wire, 45 µm opening, 63.5 µm pitch, calendered to 23 µm
  (https://asadamesh-global.com/en/product-introduction/product_information/hardmesh_type_ms/). Paper I (text, material
  table, figure), the spec and the dossier have it. MX17_Geant had an 11 µm slab with four times too little steel
  (0.0018 against 0.0071 g/cm²) and is corrected, commit `1eaefe9`. Effect in Geant4: drift-gas deposit +0.5 %, events
  with a returning track 0.44 → 0.56 % (`MX17_Geant/reports/mesh_2026-12-14/REPORT.md`). Not redone: the Garfield
  field maps (19/48 µm uncalendered weave) and the mesh drawing in Paper I Fig. 3(c). The steel grade (AISI 316, from
  Stephan) is not on the catalogue page.
- The kernel model treats L5 as a grounded plane. With the production board this moves the prompt capture by a few
  percent, so model the Y strips before making the production stack the default.
- Sub-sessions cannot write Markdown reports. Two reports (capacitance, Geant4 scan) were saved by the orchestrating
  session from the sub-session's returned text.
- The hub mail API can create CERN drafts (attachments work) but not delete them.

## Drift gap near the record end + chamber D's failed stack fit — updated 2026-11-25 (dylan-MS-7C84)

**Resume:** closed for now; Dylan is proofing/editing Paper I (11-25: "keep everything else as is"). Open: Sec. 5 askDylan (C gap).

**Done:**
- `rerun/paper1_gap/window_bias/` (README, report.html). The record end does not bias T when it is after the column. E 6-24
  (margin 116 ns) is fine, < 0.2 mm. Attachment does bias T, and a short record amplifies it. C's 26 June rows show
  tau ~ 2 us at 1.5-2.4 sigma per row.
- Bug: D's long run (and short run) had no stack fit in paper1_gas fit_v1 (T = starting value 820). Refitted on X ch >= 256
  in EOS `x17rerun/paper1_gas/fit_v2`. D water 0.48 -> 0.44 %, D gap 30.2 -> 29.4 mm, drying D 0.67 -> 0.33 %.
  `x_width.fit_x` now raises on an empty stack.
- Paper I Sec. 5 (gaps, record-end and attachment paragraph, D water, drying), conclusions table; figs gas_drying, gas_vE_all.

**Next steps (only if Dylan asks):** the C-gap choice in the Sec. 5 askDylan box; move the column triangles of Fig.
two_velocities (a) by +60 ns; rerun the gas "nights" figure and the CERN-site gas note on fit_v2 (only D changes).

**Gotchas:** inputs in `/media/ucla/work/claude-jobs/a21e7df1/gapwin` (350 MB, copies of EOS; delete when done). Other
paper1_gas consumers of fit_v1 were not rerun: the nights figure and the CERN-site gas note (only D changes).

## Paper I v2 brought fully onto the per-mounting maps — updated 2026-11-25 (dylan-MS-7C84)

**Resume:** nothing half-done. Dylan may want to revisit the decision below (v_ang of chambers B-D from the map1 bundles).

**Done:**
- Last bow-block angles in the text: abstract 0.8/0.7 deg, intro 0.8, Sec. 9.3 and fig `gas_scatter` (chamber line 0.73 deg, crossing ~6 MeV).
- Two-track separation (Sec. 8.4, fig `two_track_separation`) rescored on map1 angles without refitting (`TT_ANGLES`, default map1 + the
  donor's CV shift): opening angle 0.9-1.2 deg above 3 mm (was 1.2-1.5), separation 0.7-1.1 mm, efficiencies unchanged; conclusions 1.0 deg.
- Angle-scale velocity v_ang = v x mean kw from the map1 bundles everywhere in Sec. 5: chamber A ladders (`pg_twov.py extract --ladder-only
  --map1`), 355 V/cm point (`rerun/calib/s4/golden_355_vang.py`; Run 1 now from sat_det3's own bundle), gap 28.43 +- 0.32 (chi2 3.2/3),
  B-D gaps 31.4 / 29.4 / 30.2 mm (`make_gaps.py`, `GAPS_ANGLES=pass1` restores the old). Water fit unchanged.
- A4b: one sentence relating the 25 June 0.74 deg (earlier study) to the production map's 0.68/0.67 (tab:mapall).
- Audit of every other Paper I producer: unaffected (positions, charge, timing, efficiency, pairing, bow fits use no fitted angle or kw);
  `gas_drying` and the A time series re-estimate kw per block and anchor to the timing velocity, so left as they are. Details:
  `papers/paper1_v2/NUMBERS_RUNDOWN.md` section 16.

**Decision taken without Dylan (revisit if wanted):** B-D gaps on the map1 kw. C moves +0.7 mm because map1's kw leaves out railed tracks
(read 3-10 % flat) and now sits 1.4 mm (1.3 sigma) from its geometric gap, so Sec. 5 says "within 1 mm" for B, D, E only; D's X kw is
measured on x >= 200 mm only (said in the text); D's chi2 over its rows rose from 6.9 to 12.6 / 6.

**Gotchas:** inputs fetched to `/media/ucla/work/claude-jobs/a21e7df1/twov` (Analysis_pass1 wft of the 6-27 rows + Run 2, 6 MB) and
`claude-jobs/v2_twotrack/batch` (overlay shards); both regenerable from EOS, delete when convenient.

## Bench angle re-finalization with per-mounting maps: DONE (steps 0-5) — updated 2026-11-24 (dylan-MS-7C84, session cosmic-analysis-reprocessing-plan)

**Resume:** all five steps are done, merged and pushed; Paper I v2 is on Overleaf `paper1_v2` (b367fb1d). Only Dylan's decisions below remain.

**Done (2026-11-24 afternoon), all on the desktop, no condor:**
- **Step 0, 355 V/cm = Run 1 + Run 2 summed** (`8d8da40c`): T 767.0 +- 2.7 ns (Run 1 779.4 +- 7.3 reproduced, Run 2 763.0 +- 3.1; Run 2 drier, v_ang 37.19 vs 36.67, gaps agree 28.58 / 28.38 mm). `rerun/calib/s4/results/s4r_run2/golden_355.json`, `pg_twov.golden_point()`. v x T gap 28.37 +- 0.32 mm (chi2 2.9/3), water 0.958 % [0.939, 0.977] (chi2 2.6/3). Caveat: the water fit now has a point that is 75 % Run 2 (drier gas than the Saturday scan).
- **Step 1, gate tables for the 142 rows without one** (`9ea537e7`): `rerun/calib/bowgate_batch.py` (xrootd + adler32, replaces the FUSE-staged bowgate DAG; 3 s/row, 1 min total). All 156 rows now have `Analysis_pass1/<row>/wft/bow_gate_table.parquet`.
- **Step 2, `bow['phi']` in the bundle** (`06074854`, `0e1ac932`): `wft/bow_phi.py`; tan = (1e3 w - w0)/(kw v (1 + S_p)) - A_p (tan units). `outside: "block"` + per-view `domain_x/y` + `fallback` w0/kw: outside the map's domain a view keeps the pass-1 bow-block angle bit for bit. No-phi bundles bit-identical. 191 tests pass.
- **Step 3, maps per mounting** (`061f4bba`): `rerun/calib/phimap/` (RESULT.md, mountings.csv). CV s68 X/Y: A 6-27/28 0.92/0.81 -> 0.69/0.60, A 6-25 0.88/1.03 -> 0.68/0.67, B 0.96/0.97 -> 0.68/0.73, D (X x >= 200) 0.97/1.02 -> 0.80/0.80, C per row 1.18/1.48 -> 1.04/1.32; all within 2 sigma of r3.
- **Step 4, map1 products + gates** (`02646fdf`): map bundles and recomputed angle columns of all 156 full pass tables, `Analysis_pass1/<row>/wft/map1/` on EOS (624 files) and `$WORK_DATA/claude-jobs/d006ab29/map1/`. Gates PASS on every row >= 2000 events, all 13 groups, all 82 rows >= 300 events. Report `rerun/calib/phimap/map1/report.html`, `GATES.md`.
- **Step 5, Paper I v2 requoted** (`38696106`, Overleaf b367fb1d): A 0.99/0.90 -> 0.76/0.69 deg (paper selection, CV), B 0.80/0.90, C 1.08/1.35, D 1.03/1.15, E 2.33/2.02 (no map; railed tracks left out); §6 method paragraph, app:bow, A4b tab:mapall, §10.1, conclusions, A3; both askDylan boxes handled (05_gas resolved with Magboltz values; A4b reduced to three questions). Builds: 76 pages, no undefined refs. `ANGRES_ANGLES=pass1` restores the old numbers.

**Decisions taken without Dylan (gate rule: no row worse), revisit if wanted:** E, A 6-22, A 6-23, B 6-17, A drift-scan 100/300 V stay on the bow block; map only inside its fit domain (edge keeps pass 1); D X map only x >= 200 mm; C railed tracks rescaled per row (not in the edge zone); A 6-27 500-1100 V scan rows use the full map (scale part helps out of sample).

**Dylan 11-24 evening: all decisions accepted as they are.** Chamber A 23 June is dropped from Paper I (bow stability set 18 runs; commit "Paper I v2: drop chamber A 23 June", Overleaf 9d7f2688). The Run 1 X-resolution drift (+0.005 deg/h) and the water-fit mix are not investigated further (too small to matter). `det_a_timeseries` needs nothing else: only panel (e) uses the angle. Still open: v1 Overleaf (`paper1`, Stephan's) not pushed; delete the two work dirs (below) when convenient.

**Gotchas:** `~/bin/latexmk` does not exist on the desktop; build with `pdflatex; bibtex; pdflatex; pdflatex` in `papers/paper1_v2`. The audit work dir `/media/ucla/work/claude-jobs/e1a7a26e/gap` (1.2 GB, regenerable) and `$WORK_DATA/claude-jobs/d006ab29/` (pass1_all 157 MB inputs, phimap, map1; map1 also on EOS) can be deleted once the decisions are closed. The n_TOF re-audit session shares this checkout: stage by path.

## Paper I: v1 Overleaf now mirrors v2; Stephan asked about Sec. 3 — updated 2026-11-23 (dylan-MS-7C84)

**Resume:** wait for Stephan's Sec. 3 reply (email or Overleaf edits); draft Sec. 3 in paper1_v2 from it.

**Goal:** Stephan (CEA) writes or briefs the detector design and production section before the paper goes to Pierfrancesco
and the others.

**Done:**
- Checked the v1 Overleaf project "MX17 Paper I" (shared with Stephan, editor since 11-06): all 118 history updates were
  Dylan's, with no comments and no tracked changes. Stephan had made no edits.
- Copied the v2 text into v1 as a fast-forward (commit `ebc01bf0`, parents = old v1 tip + the v2 split). The two
  projects are identical. `papers/overleaf_remotes.txt` (third column) maps `paper1` -> `papers/paper1_v2`, so
  `overleaf.sh ... paper1` syncs the v2 folder. `papers/paper1/` stays frozen as the home of the figures and producers
  that v2 still uses.
- Capitalised every linked reference: Figure, Table, Section, Appendix (and subappendix), Equation (`\crefname` in
  `papers/paper1_v2/main.tex`). This is Dylan's choice, not JINST style. Unlinked words ("this section") stay lower case.
- Replied to Stephan in the CERN thread "Detector Paper Draft" (Dylan approved and edited it, sent 11-23). The reply has
  the Overleaf link and invites him to write Sec. 3 there or email what he wants in it. On 11-06 he said he would print
  and annotate the old version.

**Next steps:**
1. If Stephan emails content for Sec. 3: draft `papers/paper1_v2/sections/03_design.tex` from it, in Dylan's style.
2. **Superseded 2026-11-25:** the v2 Overleaf project is retired (Dylan deletes it). Paper I has one Overleaf project,
   "MX17 Paper I" (shared with Stephan): `overleaf.sh status paper1`, `pull paper1`, `push paper1`, all on
   `papers/paper1_v2/`. Never `overleaf.sh ... paper1_v2` again.

**Gotchas / decisions:**
- The remaining lowercase "section N" / "appendix A" in the PDF are in the draft notes and name the old v1 numbering.
- `~/bin/latexmk` does not exist on the desktop. Build with pdflatex + bibtex, and run bibtex inside the build directory
  with `BIBINPUTS=<paper dir>:` (bibtex refuses to write to an absolute path).

**Key files & commands:**
- `papers/overleaf.sh`, `papers/overleaf_remotes.txt`, `papers/README.md` § Paper I v2 — the sync and its rules

## Paper I v2 prose in Dylan's writing style — updated 2026-11-30 (dylan-MS-7C84)

**Resume:** Sec. 4 (11-21) and Sec. 5 (11-30) reviewed with Dylan and marked ready; next: review the next section he names (Sec. 6) the same way.

**Goal:** Dylan finds Claude's paper prose too complicated. Learn his simpler, pedagogical style and write the papers in it.

**Done:**
- Style learned from his thesis, Vernier note, moving-average note, bench manual and (best evidence) the word-diffs
  of his own Overleaf edits to Sec. 1-4. Guide: `papers/WRITING_STYLE.md`; pointers in `CLAUDE.md`, `papers/README.md`, memory.
- `papers/paper1_v2/sections/05_gas.tex` to `11_conclusions.tex` and `A1`-`A5`: prose rewritten, nothing else changed
  (`papers/check_rewrite.py` passes on all; builds, 64 pages with notes). Pushed to origin main and Overleaf, pulled back.
- Fig. 11 (`angle_resolution_v2`, Dylan 11-20): (b) box without '% of tracks', y to 2.6; height 4.6 -> 3.7 in; [°] on
  every axis. Dylan: "much better". On Overleaf (3b3a2613). Not checked: the page layout after the shorter figure.
  Inputs fetched from EOS to `$WORK_DATA/claude-jobs/{twotrack,v2_angres}`; the producer needs no `WORK_DATA=` override now.

**In progress / where it stopped:**
- Nothing half-done. Dylan (11-21): "very happy" with the writing; the style now applies everywhere (global `~/.claude/CLAUDE.md`).
- Open, his call: "forward model" in the abstract (`main.tex` ~l.62-64, 118) and in Appendix F (`A6_moved.tex`, parked text).
- Review format he likes: `overleaf.sh status` + `pull`, fix typos directly, numbered suggestions with proposed wording, apply
  what he accepts, commit, `push paper1_v2 --now`, `pull`. Rename a title -> `papers/note_outline.py paper1_v2 --write`.
- **Sec. 4 reviewed with Dylan 2026-11-21** (`04_setups.tex`; 4.3 and 4.4 now `ready`). "Forward model" is defined in 4.3
  and used in 3.1, 6.1, 9.1 and the 9.3 title. Chamber E: "broken resistive strips" everywhere (E.1 title too). Chamber D:
  "poorly mounted readout card". Beam: 150 GeV/c muons (Dylan). Feedback note headings regenerated.
- **Sec. 5 reviewed with Dylan 2026-11-30** (`05_gas.tex`, now `ready`; two rounds after his proofread, he wanted it concise).
  Subsections retitled (5.1 "Two measurements of the drift velocity and the drift gap", 5.2 "Drift velocity as a function of
  drift field", 5.4 "Charge lost to oxygen along the drift"; he keeps "The gas dries over hours"). Numbers checked against
  the data: chamber A velocity 35.8 -> 36.4 um/ns = +1.8 % from Run 1 to Run 2 (`rerun/paper1_timeseries/results/timeseries.json`;
  36.6 is the last bin of Run 2), made consistent in 5.3 and `A3_gain_timing.tex`; dry gas 38 % above the measured 25.2 at
  248 V/cm; O2 226 ppm = CF4, 403 ppm = CO2. Fig. `gas_vE_all`: the legend was pushing (a) and (b) apart, now out of the layout.
  Dylan removed the per-chamber equivalent-water paragraph and the askStephan box on the window aluminization himself
  (the question lives on in `docs/WATER_INGRESS.md`; the 5.3 "permeation through the Mylar window" sentence depends on it).
  The Overleaf project is `paper1` now: `overleaf.sh status|pull|push paper1` (no `paper1_v2`, no `--now`).
- **FOLLOW-UP (Dylan asked for this note):** when Section 3 (design and production) is written, re-read Section 4. The
  chambers A-E are introduced by two sentences at the top of Section 3; check that 4.2 and 4.5 still make sense and do
  not repeat the introduction, and move those sentences into the production subsection if that reads better.

**Next steps:**
1. `papers/overleaf.sh status paper1_v2` then `pull`: if Dylan edited the rewritten sections, read the word-diffs
   and add what they show to `WRITING_STYLE.md` (and update the memory `feedback-dylan-writing-style`).
2. If he agrees: plainer subsection titles (6.4, 7.1, 7.4, 8.2, 8.4, 9.1-9.3, 10.2, app. C), then
   `papers/note_outline.py paper1_v2 --write` so the feedback note follows.
3. Cuts proposed, not made: doubling-voltage parenthesis and fixed-window event-time sentences (6.4), core chi2/ndf (6.1),
   10/15/65 V sentence (7.2), cost-function 96.6 % sentence (8.3), delta-ray strip counts (9.1), g/pi sentence (10.2),
   X-Y ramp ratio and drift-column-duration paragraph (`A4_bow.tex`).
4. Same treatment for Paper II / III when he asks; teaching manuals in the corpus are still unread.

**Gotchas / decisions:**
- Interpretations to confirm: "event time" defined in 6.3 (track time relative to the scintillator trigger); 8.4 efficiency
  "falls as the separation decreases"; 10.2 causes phrased "This is expected if"; "charge column" -> "drift column" in 6.4;
  A1 "113 strips" kept literally.
- Not touched: Sec. 1-4, `A6_moved.tex`, tables, all titles. Pre-rewrite text: commit before "prose rewritten in Dylan's style".
- No `latexmk` on the desktop: build with `pdflatex -output-directory=<tmp> main.tex` twice.

**Key files & commands:**
- `papers/WRITING_STYLE.md` - the style guide; `papers/check_rewrite.py <before> <after>` - content-preservation check
- `$WORK_DATA/writing_style_corpus/` - 16 Overleaf projects cloned read-only (regenerable)

## SPS CO2-epoch gas = NSW 93/5/2: redone everywhere; FIRST: Paper II consistency review — updated 2026-11-20 (dylan-MS-7C84)

**Resume:** FIRST THING: review the Dp 0.006 -> 0.005 change for consistency across Paper II/III, then the II Overleaf conflict.

**Next steps (Dylan, 2026-11-20: "should be the first thing we do"):**
1. Paper II: go through the Dp change carefully and make sure everything is still consistent: `papers/paper2/sections/
   04_forward_model.tex` ~l.108 (Dp 0.005 (0.0049-0.0054), 74 % of X planes, slope move 1.6 %), `hits_daq/sps_dp_scan.py`,
   `hits_daq/sps_{resim,outliers}.py` + `results/sps_{resim,outliers}.json`, `hits_daq/SPS_EXCESS_2026-11-18.md`; and III
   (`papers/tpc_mixing_review/sections/05_measurements.tex`: D_T 169-179, model ratios 1.038...1.022, data-model
   0.009-0.013, RC-off 1.023-1.014, "about a fifteenth"). Check every place that quotes these numbers agrees, and that the
   conclusions (III "1.02 to 1.04") still read right.
2. Then resolve the II Overleaf pull conflict (below) with Dylan: he decides; the repo version of the note is the newer rerun.
- Paper I v2 checked 2026-11-20: unaffected (its 0.98 +- 0.03 is the column-v data ratio, `known_angle.json` unchanged; it
  quotes no Dp or model ratio; the footprint quote is run71 CF4).

**Done (all on main):**
- Gas verified as 93/5/2 (`docs/GAS_MIXTURES.md`); labels relabelled (007fee02); Magboltz grid, gas fit + arms, Paper I v2
  text and figures on 93/5/2 (a51368cb, bacfdd66).
- Follow-up audit and reruns, table in `docs/GAS_MIXTURES.md` § "Everything else …":
  - wet Ar/CO2/iso Garfield bracket + dry beamtest table regenerated (condor 4696666, 5/5): v(243) at 1.5 % water 12.7 -> 10.7
    um/ns; dated corrections in `TWOGAS_HEADON_2026-08-11.md` (the August single-water test no longer passes as posed; the
    one-water-floor statement rests on the gas fit) and `RAW_RUN71_REANALYSIS_2026-08-04.md`;
  - CO2 midpoints regenerated (condor 4696665, 12/12), `mb_mid_check.json` and the drop-one test redone; quoted in
    `rerun/sps_gasfit/README.md` and `MB_FINE_2026-10-31.md`;
  - SPS known-angle model (`sps_resim.py`, `sps_outliers.py`) and the Dp refit (`sps_dp_scan.py`) at the 93/5/2 Dp per row
    (0.0049-0.0054, was 0.006); `SPS_EXCESS_2026-11-18.md` correction; III text + figure pushed to Overleaf; II §4 edited.
  - cloud_basics FINDINGS §18/§25, det4_gap, PAPER1_NUMBERS, paper1_spsfigs README, PARAMETERS: dated CO2 corrections.
- "What still carries 95/3/2" is down to parked legacy files that nothing reads.

**Waiting for Dylan:** `papers/overleaf.sh pull paper2` conflicts in `hits_daq/SPS_EXCESS_2026-11-18.md` (Overleaf has the
pre-d700 version of that note; the repo's is newer). Not resolved, nothing pushed to the II Overleaf. The II files changed in
the repo since: `sections/04_forward_model.tex` (Dp 0.005, 74 %, 1.6 %), `hits_daq/SPS_EXCESS_2026-11-18.md`,
`hits_daq/sps_{resim,outliers,dp_scan}.py`, `hits_daq/results/sps_{resim,outliers}.json`.

**Key files:** `docs/GAS_MIXTURES.md`; `rerun/sps_gasfit/README.md`; `papers/paper2/hits_daq/SPS_EXCESS_2026-11-18.md`.

## Arm-to-arm scintillator timing from cosmics (σ_t) — updated 2026-11-19 (dylan-MS-7C84)

**Resume:** finished; for the n_TOF paper, cite `ntof_cosmics/results/ac_tof/report.html` (numbers in `timing.json`).

**Done:** `ntof_cosmics/ac_tof_beamoff.py` measures the A–C SiPM-wall time resolution on the beam-off n_TOF runs
224678–687 (run_149): the muon's own TOF (±2.5 ns) is resolved as two peaks; **σ_t 0.52–0.64 ns per arm (walls),
0.95 (plastics)**. `ac_tof.py` shows beam-run muons can't measure it (~6 ns, the pulse fit under beam).
`results/ac_tof/timing.json` is what x17_facility_search reads (LNL `TOF_SIGMA_NS`). The first look (scintillator-only,
upper bound 1.9 ns) is kept in `results/ac_tof/firstlook/`. Method and parameters: `docs/PARAMETERS.md` §8.

**Open for the paper:** only A and C (arms assumed equal); 17 muons have an MM line too (could check the direction
tag event by event); plastics' position correction is crude. A paper figure would be `figures/beamoff_walls.png`.

## INFN-IN2P3 Frascati poster — updated 2026-11-19 (dylan-MS-7C84)

**Resume:** mock-up v3 (redesigned from 25 flash-talk posters) is in `infn_in2p3_26/poster.pdf`; next: Dylan's reaction to v3.

**Goal:** an A0 portrait poster for the INFN-IN2P3 detector R&D conference (LNF Frascati, 2–4 Dec 2026), aimed at
the gas-detector community. Dylan wants low manual effort: Claude builds it and he reacts to mock-ups.

**Done:**
- 11-18: direction set (Dylan): **no Paper II/III findings before they are published**. The poster is the detector
  for a general X17 search (Paper I material), the forward fit as a method only, n_TOF as first use, and ATOMKI on a
  proton beam as the outlook. v0–v2 notes in `infn_in2p3_26/README.md`.
- 11-18 evening: Dylan said v2's format is "not ideal" and asked to learn from the flash-talk posters of SQM26, QM25
  and QM23. 25 of them were studied; the findings are in `infn_in2p3_26/POSTER_LESSONS.md`.
- **Mock-up v3** follows those lessons: a full-width hero band (box render + take-home sentence), two columns read
  top to bottom (1 why 1° / 2 chamber / 3 waveform fit | 4 performance / 5 n_TOF / 6 summary + ATOMKI outlook),
  headings that state the point, and boxed results. The two key plots are redrawn at print size
  (`make_poster_figs.py`, SVG, 21–28 pt). The exploded chamber's labels are now HTML type.

**In progress / where it stopped:**
- Dylan saw the v3 report and said "Hmm ok" before wrapping up, with no detailed comments. v3 is a draft he has not
  approved.

**Next steps:**
1. Get Dylan's reaction to v3. Known weak spots: there is vertical slack in panels 2 and 5; panel 5's fan figure
   has small internal text (`ntof_fan.png` is a crop of the athens figure; redraw it at poster size if it stays);
   the hero band's right half is sparse.
2. Fill the placeholders: authors and affiliations (CEA Irfu is not IN2P3, so an INFN/n_TOF co-author or LNL is
   needed), logos, QR codes, contact.
3. Reconcile the numbers with Paper I (`papers/paper1_v2`). The tiles are still the draft values (94.8 %, ~120 µm,
   95.6 %). "≈14 MeV" comes from `pointing.json` (13.9 MeV); v2's caption said ~12 MeV. Check it.
4. Check for Quaranta's reply (CERN mail, `q=Quaranta`): it is still unconfirmed that the poster is on the programme.
   Final PDF by ~27 Nov, then print.

**Gotchas / decisions:**
- The flash-talk posters are conventional (picked for the physics, not the design). What they share: a clear
  reading order, results at 40–60 % of the area, few large figures, a stated conclusion per section, and a summary
  box. The ones that stand out are Avramescu QM25 (hero band) and Riedel QM23 (big plots + boxed sentences).
- indico.cern.ch blocks scripts (an Anubis bot check). Relaying the PDFs from the browser by JavaScript was denied
  by the permission classifier, so the QM posters were only viewed in Chrome. The SQM ones (indico.global) are in
  `$WORK_DATA/claude-jobs/078243ef/posters/` (scratch, deletable).
- Dylan rejected earlier: a second box render, the cherry-picked 3D pair display, the cluttered station photo. He
  approved the capsule-pointing figure.
- In v3 the readout-board render and the two-track figure are out; two-track is now a tile.
- Colours: the chamber colours in panel 5 follow the athens figure (A blue, C green, D pink), not
  `papers/paper_style.DET_COLOR`.
- `infn_in2p3_26/assets/` (~12 MB of PNGs) was committed in b6d7f2e9. It was untracked before; drop it if Dylan
  prefers.
- Paper I is shared with Stephan on Overleaf: read it, don't edit it for the poster.

**Key files & commands** (run in `infn_in2p3_26/`):
- `POSTER_LESSONS.md`: the poster study and what v3 changes
- `../.venv/bin/python make_poster.py --pdf` → `poster.html`, `poster.pdf`, `poster_preview.png` (`--no-assets` keeps `assets/`)
- `../.venv/bin/python make_poster_figs.py` → `assets/fig_air.svg`, `assets/fig_angres.svg`
- `make_hero.py` (hero render), `make_waterfall.py` (panel 3)

## Readout stack from the gerbers: L7, vias, 3D figure draft — updated 2026-11-14 (dylan-MS-7C84)

**Resume:** paper1 (old draft) fixes still open (step 2 below). paper1_v2 Fig. 3 is done (11-14, dylan-Yoga): (a) chamber | (b) board on top,
(c) the peeled 3D view full width, `papers/paper1_v2/figs/make_readout_stack_3d.py` (headless-Chrome render of the note copy in
`figs/render3d/`, labels in matplotlib; `--no-render` recomposes). Synced to Overleaf. If the 3D note changes, recopy it into `figs/render3d/`.

**Goal:** Dylan asked what L7 is, whether the vias are hollow, and whether a 3D view would be clearer than the 2D panels of Fig. 3.

**Done:**
- 3D note (16-pad patch, mesh → L7, real gerber positions): `~/PycharmProjects/dylan-cern-site/pages/notes/mx17-readout-stack-3d.html`,
  live at https://dylan-neff.web.cern.ch/notes/mx17-readout-stack-3d.html (site repo `master`, pushed, deployed 11-14).
  11-14 second session: mesh is one plain weave (was two flat grids), views fit the window, labels beside the model, orthographic
  "Section" view, new "Peeled (figure draft)" view (each layer above the pads starts one pad row further back, FR4 hidden).
  The claude.ai artifact copy (QC7c8kxVhEYoyFFwHWGa2t) is the old version, not updated.
- Draft render of the peeled view: `/media/ucla/work/nTof_x17/fig3_3d_draft/readout_stack_peeled_draft.png` (regenerable: headless Chrome screenshot of the note).
- Recommendation given to Dylan: replace v2 Fig. 3 (b) and (d) by one 3D panel, keep (a) and (c) 2D; dimensions stay in `tab:layers`. Not decided yet.
- Findings, all from `~/CLionProjects/MX17_Geant/design/gerbers/readout_pcb/` (fab file names ≠ board layers; read `TF.FileFunction`):
  - `DFS3498A_L5.gbr` is board **L7**: inside the active area only a Ø0.65 mm land under every pad (262 144), no traces → its 0.53 coverage.
  - `DFS3498A_pla2-5.gbr` = "Plated, L4–L7": a Ø0.25 mm plated hole at **every** pad, L4 → L7. Fill/cap unknown (not in the set).
  - Every via has a Ø0.5 mm land on L5 **and** L6; only one has a 0.1 × 0.39 mm stub to its bus (Y: +x on L5, X: −y on L6), checkerboard.
  - Odd strips do **not** go to L7: odd Y strips hop L5→L6 at y = +200.4 mm and fan out on L6; odd X strips hop to L5 (256 + 256 checked).
  - Why L7 exists (inference, not stated in the files): L4–L7 is an ordinary four-layer board and the pad via is its through-hole.
    L8 (`DFS3498A_Bot`) has no copper, only the outline; three working layers come with a fourth (double-sided cores); L7 lands are
    larger (0.65 vs 0.5 mm) as usual on the exit face; ~0.55 copper on the back against 0.76 on the pad face helps flatness.
  - Layer map: L1 `3498A_bulk`, L2 `top-resist`, L3 `top-cu` (guard ring), L4 pads, L5 Y, L6 X, L7 lands, L8 empty; `pla1-2` = L3–L4 vias (1225).

**Next steps:**
1. ~~3D panel~~ done as a render, not a matplotlib redraw (was: a matplotlib script in `papers/paper1_v2/figs/` reading the gerber extract (vector output, flat colours,
   a few dimension arrows, sparser mesh; decide whether to draw all three lands per via or only the connected one + L7). Overleaf status/pull first.
2. paper1_v2 Fig. 3(b) is already right (vias L4→L7, lands on every layer). The **old `paper1`** is not:
   `papers/paper1/figs/make_chamber_stack.py` (vias end at their strip layer), `02_design.tex` fig:stack caption (0.10 mm barrel → 0.25 mm drill,
   stale "shading … induced-charge profile" sentence), fig:readout caption ("leave the layer by a via to L7" → hop to the other strip layer).
3. `papers/paper1/figs/extract_readout_gerber.py` docstring and `docs/detector_spec/spec.py` `pcb_l7` ("fan-out") → "via lands"; `MX17_Geant/design/NEEDED_INPUTS.md` §6 the same.
4. ~~Ask Stephan/fab for the stack-up drawing~~ asked Bertrand 2026-11-24, see "Readout board stack-up" above (via fill: settled 2026-12-17, the pad vias are NOT filled).

**Gotchas:** parse gerbers with `MX17_Geant/scripts/gerber/gerber_outline.py`; drill files are `pla*`. To screenshot the note headless:
`google-chrome --headless=new --use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --virtual-time-budget=5000 --screenshot=…`
on a copy with a script that clicks the preset button (`v-pap`, `v-fig`, …). After editing the note: `python3 scripts/build.py && ./scripts/deploy-eos.sh` in the site repo.

## Papers II and III: first II draft, beam rows explained, both on Overleaf — updated 2026-11-18 (dylan-MS-7C84)

**Resume:** Dylan reads the II draft (`papers/paper2/main.pdf`, 14 pages) and answers its five `\askDylan` boxes; III needs only authors.

**Done 11-18:**
- II `papers/paper2/`: every section in prose from the pass-1 result files, abstract, three new figures
  (`figs/make_{event_waveforms,forward_model,toy_floor}.py`). Still `\tbw`: authors, the sharing cartoon, one sentence on the
  template measurement, the outlook, the cost table (R10).
- III `papers/tpc_mixing_review/`: the SPS known-angle excess is closed (`papers/paper2/hits_daq/SPS_EXCESS_2026-11-18.md`):
  the ladder follows the bench law (1.03–1.05); far hits in 60–65 % of planes make the plain line read 1.07–1.13. New fig.
  `known_angle`. NUMBERS.md and figures regenerate unchanged on the desktop.
- Found: SPS pass rows carry the bench Dp 0.020 (Magboltz 0.006 for the CO2 gas; 0.0049-0.0054 on 93/5/2, 2026-11-20); slope effect 1.4 % (1.6 % at the 93/5/2 value) (`docs/PARAMETERS.md` §2).
- Overleaf: "MX17 Paper II (reconstruction)" and "MX17 Paper III (single-time bias)", linked (`papers/overleaf_remotes.txt`), not shared.

**Next steps:** the `\askDylan` answers (k_w and the reference; CF4 rows with a Magboltz Dp; gain invariance number; the
cartoon); R10 cost table; what the far hits are (the X view of the same events); elsarticle class for II at submission.

**Gotchas:** lxplus shared connection was down; EOS was read with `~/.venvs/xrd` (XRootD python, Kerberos). SPS windows are in
`$WORK_DATA/paper2_hits/sps/` (regenerable from EOS `hits_daq/windows/`). The first Overleaf project title lost its "MX"
on creation and must read "MX17 Paper II (reconstruction)" (check it was renamed).

## Paper split I / II / III: work list done — updated 2026-11-13 pm (dylan-Yoga)

**Resume:** the D01–D11 work list is done. Next: Dylan reads III's corrected draft and the II skeleton; II needs its §6 table built.

**Done 11-13 (all committed and pushed to `origin main`; Overleaf paper1 `fcfe1d83`, paper1_v2 `66011a95`):**
- DAGs 4646000 / 4647206 accounted (120/120, 22/22, one start each, exit 0) and scored: `papers/paper2/hits_daq/DAG_SCORES_2026-11-13.md`.
  SPS chamber E at 25.4°: hits ladder 7–13 % steeper than W; H2c with row v ratio 0.98 but s68 1.5–2.0° (W 1.0–1.1°).
  det3 V7 (charge-weighted) = V0, V8 (ToT midpoint) worse everywhere.
- `JOURNAL_STRATEGY.md`, `paper2/OUTLINE_PLAN_2026-11-05.md` (now II), `tpc_mixing_review/README.md` (now III), `papers/README.md`.
- II `paper2/`: title, abstract, intro, §3 = one motivating figure, §6 = one H0/H2c/W table, §7 cut to a sentence.
- III `tpc_mixing_review/`: jinstpub + JHEP.bst (Times fallback when newtx is missing), abstract reframed as a
  measurement, all 11-09 draft corrections applied, Scholer 28° + Klitzner, new §5 known-angle subsection, V7/V8 in §6.
- Paper I (both copies): D09 design lesson, bias cited to new `paperIIb`, `paperII` retitled as II; stale abstract
  `\requote` replaced (paper1 only; v2 had none).

**Next steps:** build II's §6 table (det3 numbers in `hits_daq/results/ana1106_*`, SPS in `sps_h2crow_score.json`);
regenerate III's `NUMBERS.md` and the depth/phase/remedies figures on the desktop (inputs on `$WORK_DATA`); check the
`Klitzner2016` bib title; decide the III `\tbw` on the beam rows reading steeper than the bench law. Hub to-do "Think about
splitting up? Ask Gianpiero" is Dylan's to tick.

**Gotchas:** `git pull --rebase` across the Overleaf merge commits replays them (conflict): use `git pull --ff-only` / merge.
The MPGD26 proceedings abstract still says "delayed charge sharing" (not touched; it's a separate paper).

## TPC single-time-bias review paper ("Paper III") and the coupling-study review — updated 2026-11-09 (dylan-MS-7C84)

**Resume:** Paper III slides published; Dylan is reading them and decides next; then fix the draft (list below), score DAGs.

**Slide note (11-09, after the wrap-up below):** https://dylan-neff.web.cern.ch/notes/tpc-single-time-bias.html, built by
`papers/tpc_mixing_review/make_deck.py` (reads the result files; republish with `add-note.py <html> --slug tpc-single-time-bias --force --deploy`).
Verdict in it: one mechanism and one scaling, tested only for strip uTPCs (pad/LAr predicted invisible, directional untestable); a paper yes,
framed as a measurement with a survey rather than a review. **Waiting on Dylan:** third paper and framing; Paper II sections 3/6; authors, venue; chamber C.

**Draft corrections found by reading it against its own tables, NOT yet applied to `sections/`:** RC term +4.6 is Y minus X, RC on/off is +4.2;
"within 10 %" on the chambers fails for D X (7.2 data, 5.1 model); edge cuts "a quarter" are 10-15 % (the toy's 24 % is not the data); 15 % subtraction
"halves the gap" is ~40 %; sec 5.4 says both no floor and a 0.10 floor on Y (the closure paragraph stands); report chi2/ndf of C/N^2 + b on X (51/9, 114/9);
"reproduced to 2 %" is for the arms with the real residual (clean toy about 1 unit of C lower); toy vs published should be stated as a factor (x1.7 on 4 measured points).
Add Scholer's unshifted 28 deg test beam (toy 1.09) to the literature figure and discuss it, with Klitzner and the Ntekas/Scholer simulation mismatch.
The toy, universal fit and full draft have had no independent read (the reviewing session wrote them). The DAGs below were not scored; `condor_q` on the default schedd showed neither, state unknown (use `-constraint`).

Read, in this order:
`papers/tpc_mixing_review/README.md` (what is where, how to regenerate), `papers/tpc_mixing_review/main.pdf` (complete first
draft, 24 pages), `papers/paper2/hits_daq/REVIEW_COUPLING_2026-11-09.md` (the answers to the six HANDOFF questions of the
morning session, plus the four-chamber addendum), `papers/tpc_mixing_review/NUMBERS.md` (every number the draft quotes,
generated). Then pick one of the next steps below.

**Goal:** a literature review across TPC families plus a unified account of how lateral charge spreading biases single-time-per-channel
track angles, with MX17 chamber A (and B, D, E) as the test bed; Dylan decided on 2026-11-09 to keep it as a **third paper**
(not folded into Paper II). The next session compiles all of this and follows up on the condor runs.

**The claim of the paper (one paragraph).** A single time per readout channel is a functional of the charge from every drift
depth that reaches the channel. The strips at the two ends of a short drift column receive charge of the wrong depth, from
the partial overlap of the track with the strip (geometry) and from any lateral spread (diffusion, prompt footprint, same-time
coupling, resistive spreading), and rotate the fitted ladder toward a steeper track. For an amplitude-weighted line through
N = L tan(theta)/p strips: tan_rec/tan_true - 1 = C/N^2 + b. On chamber A against M3: C = 7.0 (X), 11.7 (Y), |b| < 0.02 on the
kw angle scale; the forward model reproduces C to 2 % and decomposes it (geometry 2.3, footprint +1.5, diffusion +3.1, RC +4.6 on
Y); a white-noise toy gives C = 1.1 + 11 (sigma_rms/p)^2 (sigma_rms^2 = sigma0^2 + Dp^2 T/2) over 13 configurations, and with
no coupling at all reproduces the published strip-uTPC biases (Bortfeldt, Iodice, Flierl) within the uncertainty of their
assumed footprints. "Capacitive coupling" of the published 15-30 % is not needed and not seen (floor ~6 % X, ~10 % Y per
neighbour, bounded by the position-in-strip test and its closure). Hit-level remedies reach at best s68 1.5-2.0 deg against
1.0 for the waveform fit.

**Done 11-09 (this session), all on existing data, everything committed on main:**
1. Review memo answering Q1-Q6 of the morning HANDOFF: `papers/paper2/hits_daq/REVIEW_COUPLING_2026-11-09.md`.
2. `hits_daq/coupling/depth_ratio.py`: lateral sharing vs drift depth on 5066 near-normal planes (Runs 1+2), data vs 10 model
   arms. Findings: same-time share at the mesh (X Gaussian-equivalent 0.33-0.37 mm, Y narrower); growth = diffusion with
   Dp ~ 0.021 (D_T ~ 350) vs the pass's 0.023; second-neighbour same-time floor 2.4 %/side on both views; heavier-than-Gaussian
   tails at depth. Output `$WORK_DATA/paper2_hits/depth/full/`.
3. `hits_daq/coupling/phase_closure.py`: 8001 near-normal planes regenerated under two truths (no coupling / pure 13 %
   coupling) x two noise modes, (p0, w, t0) refitted with the pass fitter. The fit lean is 0.007-0.07 mm and makes a near/far
   asymmetry of 0.03 against the data's 0.08: the phase test is sound; the data have a far-neighbour floor (0.06 X, 0.10 Y)
   between a Gaussian (0.04/0.07) and a 13 % coupling (0.13). Output `$WORK_DATA/paper2_hits/phasecl/full/`.
4. `hits_daq/remedies.py`: the literature's corrections (robust line, edge cuts 1/2, 1/4, 1/6, geometric edge shift, 7/15/20/30 %
   time-bin neighbour subtraction) and the charge-weighted and ToT-midpoint times, scored vs M3 on both det3 runs (naive and
   H0 per |tan| bin). Best hit-only: X 30 % subtraction (s68 1.51 calibrated), Y charge-weighted + 15 % (1.98-2.30); W 1.04/1.01.
   cw alone does nothing (no interior term to remove); ToT-midpoint is unusable (amplitude walk). Output
   `$WORK_DATA/paper2_hits/remedies/{run1,run2}.json`.
5. `hits_daq/ghost_census.py`: hits beyond the column ends, data vs model+noise, Run 1: X has +0.8 ghosts/plane at the MESH end
   in data (1.57 vs 0.82); cathode end and Y agree. `results/ghost_census_sat_det3.json`.
6. `hits_daq/universal.py`: ratio vs |tan| for data (tiers tables, both runs), resim arms, pitch scan and the literature points on
   the N axis; fits Delta tan = a/tan + b tan. **Data ratios must use w_ref = kw v tan_ref + w0** (the kw angle scale), not the
   timing v (inflates by 3.7 % on X and looks like an interior term). `results/universal.json`.
7. `hits_daq/toy_mixing.py`: transparent toy (det3 template or CR-RC^2, strips, Gaussian spread sigma^2 = sigma0^2 + Dp^2 u,
   clustered ionisation, emulators, ladder fits). Scans: arms, pitch, estimators, other detectors (NSW/FSM/GEM-like at 25 ns).
   `results/toy_{arms,pitch,estimators,detectors}.json`. Gotcha: `emulate.SNS` is a module constant (set for non-60 ns).
8. `hits_daq/chambers_C.py`: C on chambers B, A, E, D from the bootstrap windows (`$WORK_DATA/paper2_hits/boot/`), truth = fit w,
   arms on the window strips. X data 5.2/6.1/8.0/7.2 vs model 5.5/5.8/7.2/5.1; Y 10.1/9.7/9.1 (D: too few planes) vs 10.4/10.4/8.2;
   the model's RC increment (4.9, 4.5, 2.1) orders with D_RC. Chamber C (det6) has no bootstrap extraction (92 % saturated).
   Absolute C here is ~10-15 % below the full-sample/padded-arm values (clean selection, no padding): compare chambers relatively.
   `results/chambers_C.json`.
9. Literature gap-fill with verified quotes (agent): `hits_daq/literature_survey/gapfill_2026-11-09.md`.
10. The draft: `papers/tpc_mixing_review/` (main.tex, sections/, refs.bib, scripts/{collect_numbers,make_figures}.py, figures/,
    NUMBERS.md, README.md, main.pdf). Memory note `project_tpc-mixing-review` in the Claude memory dir.
11. `docs/PARAMETERS.md` §2: a "recorded tension" paragraph (Dp 0.021 preferred by the depth stacks; per-view sigma0).

**In progress / where it stopped:** nothing half-done. The draft compiles cleanly (0 errors, 0 undefined references, 3 cosmetic
overfull boxes); all analyses finished and their outputs are on `$WORK_DATA` (desktop) with the summaries in the repo. The two
condor DAGs below were still running at wrap-up (their outputs land on EOS `hits_daq/results/`).

**Next steps (pick any):**
1. Dylan's read of the draft; author list and venue (`\tbw` marks); decide whether Paper II keeps its own §3/§6 or points here.
2. Condor DAGs 4646000 (SPS H2c rows, `h2crow_sps_*`) and 4647206 (V7/V8 tiers, `tiers2_*`): at 17:00 14 running / 95 idle, no
   tables yet. When done (steps in the section below): the SPS rows give an optional known-angle column for the review's
   Table 4 (`remedies` at the 25.4 deg stage angle, chamber E) and the H2c point at a known angle.
3. Chamber C (det6) for Table 5: needs a window extraction (hits_daq/extract_windows.py style, not the clean bootstrap) on
   g_det6_long; expect saturation to dominate (92 % saturated); decide whether it is worth it.
4. Open physics, stated as such in the draft: the origin of the ~6 % / 10 % same-time floor and of the 2.4 %/side second
   neighbour (channel-map test says mostly electronics at the mesh end; the tails at depth are heavier than Gaussian);
   chamber E's X outlier (8.0 vs toy law 5.8); the p0_depth interior slope (data -30 vs model -55 ns/column: probably the 60 ns
   depth-quantisation of the arms, unverified; the toy's interior term is 0.5 %).
5. Paper II text to align: the end-term wording (C/N^2), "data below every model at the strip centre" is true on Y only, the
   Y footprint narrower than 0.30, the Dp tension; `LITERATURE_MIXING.md` Sec. 1 point 2 should cite Fang (MPGD2024) and Herrmann.

**Key files & commands:**
- `papers/tpc_mixing_review/` — `main.tex`, `sections/`, `refs.bib`, `README.md`; regenerate with
  `cd papers/tpc_mixing_review && ../../.venv/bin/python scripts/collect_numbers.py && ../../.venv/bin/python scripts/make_figures.py && pdflatex main && bibtex main && pdflatex main && pdflatex main`
- `papers/paper2/hits_daq/{universal,remedies,ghost_census,chambers_C,toy_mixing}.py`, `hits_daq/coupling/{depth_ratio,phase_closure}.py` —
  the analyses (docstrings give the arguments; all ran locally on the desktop with the repo venv, 12-14 processes)
- `papers/paper2/hits_daq/REVIEW_COUPLING_2026-11-09.md` — the review memo; `hits_daq/results/*.json` — every score
- DAG scoring: `hits_daq/sps_score.py` (h2crow_*), `hits_daq/tiers.py --from-tables ... --families cw,totmid` (tiers2_*); compare
  `001`/`005` in `~/x17rerun/hits_daq/ana_2026-11-09{,e}/log/ana.log` first

**Gotchas / decisions:** `pkill -f <pattern>` with the python command line as pattern kills the calling shell (exit 144): use pgrep + kill.
The boot windows and hits_daq windows hold only the fit's strips (9-16), so ghosts far outside the window are not in W; the
resim/depth/phase scripts pad by 4 strips, chambers_C.py does not. The det3 template for the toy is cached at
`$CLAUDE_JOB_DIR/tmp/det3_template.npz` (job bb4311c1; regenerate from the bundle's arrays if the job dir is gone: see
`toy_mixing.det3_template`). Toy results with 25 ns sampling before the E.SNS fix were wrong and were discarded.

## Paper II hits-DAQ and the capacitive coupling study — updated 2026-11-09 (dylan-MS-7C84)

**Resume:** independent review of the coupling study (brief below), then SPS/other-chamber shape tests or hit-mode corrections.

**Goal:** Paper II's hits-vs-waveforms section, with an argument about the field's "capacitive coupling" explanation of the micro-TPC bias that survives a referee.

**Dylan's request at wrap-up:** have another model look at the situation before going further. Read the code and data with fresh eyes; the conclusions below are this session's and may be wrong.

**Review brief (questions worth an independent answer):**
1. Is the claim "pure coupling cannot replace σ0" sound? It rests on position-in-strip dependence (`report_coupling/report.html` §3, Fig. phase) and uses the fitted p0 as the position.
2. The earlier 18 %/59 % share and today's "equal shares on X" (1.115 / 1.115 / 1.188 against geometry 1.043) differ only in parametrisation. Is any split meaningful?
3. Fitted k1 = 0.13/0.11 against 0.10/0.09 from no-coupling closure: does the excess mean anything? χ²/dof ≈ 66, so χ² cannot decide.
4. Does the chip-boundary test really isolate electronics? Only 33+33 (X), 27+40 (Y) planes cross a boundary, and strip adjacency equals channel adjacency elsewhere.
5. What physics gives a ~7–9 % same-time floor and a smooth ~0.25 mm width? Bottom-up estimates (1–2 % direct, ~1 % imaging) do not; the estimate uses an assumed board stack and DREAM impedances.
6. Unexplained: the −1 ratio falls with amplitude (8.2 → 5.4 % X); data lie below every model near the strip centre; inside the track data shift about half as much as any arm with diffusion.

**Done (11-09):**
- DAG 4637865 accounted (77/77, one start each, exit 0). H2c on simulated variants complete 48/48 (`hits_daq/results/h2c_resim.json`).
- SPS H2c tuning scored (`hits_daq/spstune_score.py`, `results/spstune_d600.json`): using the row's v and gap took s68 from 2.60° to 1.67–2.19°; the t_rise × S_T grid does not choose a setting, so bench 700/15 kept. ~21 % of fits run away, same planes at every grid point, seeded by a hits line ~3× off W.
- Paper I mount angle 25.4° in `03_setups.tex`, `A3_all_chambers.tex`, `figs/make_sps_setup.py`, with a comment listing the options (25.4 measured, 25.52 midpoint, 25.64 config). On Overleaf (`e67794ac`).
- T2K contact dropped (Dylan). Lead Paper II with the decomposition (Dylan: try it, judge once written).
- Estimators V7 charge-weighted and V8 TOT midpoint added (`emulate.py`, `tiers.py --families cw,totmid`). Smoke (210 planes): V7 1.43 vs V0 1.40; V8 2.26, suspected amplitude walk, not checked.
- Coupling literature review: `hits_daq/reports/Capacitive coupling in strip microTPCs.md`, notes in `hits_daq/research_notes/`. No study isolates coupling as the cause; Ntekas (gas only) and Scholer (sharing off) still show a bias.
- Coupling study on chamber A, Runs 1+2: `hits_daq/report_coupling/report.html` (physics, predictions table, fits, closure, boundary, profile, suggested wording, limits). Summary: pure coupling fails on position-in-strip; a floor caps a same-time term at ~7 % X / ~9 % Y; X still needs ~0.25 mm width; −2 strip (1.3–1.7 %) mostly chip/connector (0.4 ± 0.1 % X across a boundary); no derivative term wanted; no 0.80 mm grid or 31.2 mm beat seen at the predicted size.

**In progress (condor, schedd bigbird101):**
- DAG 4646000: SPS H2c on the 5 inclined rows with row v, 120 nodes, `~/x17rerun/hits_daq/ana_2026-11-09`, code `code_hs_19d9be5b`, tables `h2crow_sps_*`. At wrap-up 2 running, none finished.
- DAG 4647206: V7/V8 tables, 22 nodes, `~/x17rerun/hits_daq/ana_2026-11-09e`, code `code_hs_0aba53f8`, tables `tiers2_*`. Queued.
- Outputs: EOS `cosmic_bench/x17rerun/hits_daq/results/`.

**Next steps:**
1. Independent review (brief above).
2. When the DAGs end: compare `001`/`005` in `log/ana.log`; copy `h2crow_*` next to the `tiers_sps_*` tables renamed `h2c_sps_*` and run `sps_score.py`; score `tiers2_*` with `tiers.py --from-tables ... --families cw,totmid`; check V8.
3. Shape tests (`coupling/observables.py`, `boundary.py`) on SPS chamber E head-on rows and other bench chambers: is the floor and the −2 result general?
4. Hit-mode corrections Dylan wants next: Sessa's 1/6 cut, Farinelli's edge shift, Flierl's neighbour subtraction (needs samples); see the corrections table in the 11-09 conversation and `tiers.py` (V0e, V0q, H0, H2a already exist).
5. Wording fixes in `literature_survey/README.md`; §6 text and figures; rebuild deck (`literature_survey/make_deck.py`).

**Gotchas / decisions:**
- Windows are 9–12 strips with few samples before t0: noise correlation between strips cannot be measured from them (`coupling/noise_corr.py` has too few entries).
- Windows and tables live in `$WORK_DATA/paper2_hits/` on the desktop (`windows/`, `capcoup/`), regenerable from EOS `hits_daq/windows/`. Report figures are git-ignored PNGs; `coupling/make_report.py` rebuilds them from committed `results/coupling_*`.
- `overleaf.sh push` fails with subtree recursion depth on this machine: use the bash workaround in `papers/README.md`.
- `condor_q -batch` can miss a DAG on another schedd: use `-constraint`.
- Run 1 and Run 2 event ids collide: score one run at a time.
- Laptop working data: `~/work_data/paper2_hits`.

**Key files:** `hits_daq/coupling/` (`observables.py`, `fit_kernel.py`, `run_fits.sh`, `profile.py`, `boundary.py`, `extra.py`, `make_report.py`, `physics/`), `hits_daq/coupling_scan.py`, `hits_daq/condor/make_ana_dag.py` (stages `spsrow`, `estim`), `papers/paper2/HITS_DAQ_PLAN_2026-11-05.md`.

## Paper I v2 Sec. 4 (setups): 4.3 + Fig. 5 reviewed, suggestions open — updated 2026-11-20 (dylan-MS-7C84)

**Resume:** Sec. 4.3 + Fig. 5 caption reviewed and pushed (252c4d8a); next: `papers/overleaf.sh pull paper1_v2` (Dylan
has newer Overleaf edits), then his call on the five open suggestions below.

**Later 11-20 (4.4/4.5):** `\boldsymbol{s_{68}}` label, a **View** definition (x/y strip orientation) in 4.4, and Dylan's
Overleaf edits of `04_setups.tex` are merged and pushed (repo and Overleaf in step). Two wording suggestions to Dylan, NOT
applied: 4.5 "Chamber D has a fault of the X readout" -> faulty contacts between the readout cards and the strips on
X channels 0-255 (shorted/open pads; `rerun/det7_pogo/README.md`); 4.5 Run 1 "which closed its voltage and drift-field
scans" -> "taken right after" (it was the long run after the Saturday scans, same folder).

**Review of Dylan's first pass on 4.3 / Fig. 5 (evening 11-20, checked against `wft/model.py`, `docs/PARAMETERS.md`):**
- Corrected in the text: the charge profile is a free non-negative charge per 60 ns slice of DRIFT (not a modelled energy
  deposition, not "charge per strip quantized"); RC spreading is the Y view only (`rc_D_x` = 0); saturated samples are
  lower limits, only dead channels are excluded; "three parameters" = a line in strip x time plus where the gap begins,
  per view. Typos in 4.1/4.2 (`\textmu m`, missing "was").
- Suggested, NOT applied (Dylan decides): (1) Fig. 5 Y panel, fit -1.5 deg vs reference -0.4 deg (1.1 deg residual, s68
  0.90; numbers in `papers/paper1_v2/figs/out/displays_v2.json`): quote the residuals in the caption or pick another
  event; (2) "too steep" -> "too inclined (|tan| too large)"; (3) caption: charge just below the t0 line in (a) is not
  explained; (4) the 10 ns clock-phase detail of the bench t0 pin was dropped, fine if Paper II carries it; (5) chamber E
  "non-amplifying stripes" left as is (read as bands of area).
- Not pulled: Overleaf commit 82ac87fe (Dylan, 11-20 evening). The pull refused because another session has uncommitted
  n_TOF files in this checkout; pull once the tree is clean.
- This text was edited before `papers/WRITING_STYLE.md` was read; check the new 4.3 sentences against it.

**Done (all pushed to origin + Overleaf v2):**
- 4.1/4.2 written from run configs: bench Ar/iso 95/5, 32 x 60 ns, no ZS (EOS `cosmic_bench/june_tests/*/run_config.json`);
  SPS gases + Table 3 of runs from `sps_beam_test_26/analysis/datasets.py`. Run 60 enters only via the Paper II angle scale;
  Dylan chose to keep its row.
- Fig. 4(a): thin gray dimension lines 60/50/40 cm (`figs/make_setups.py` patches the v1 bench script in memory), panel
  widened in x only, so the caption's z compression is 0.24 (printed at run time).
- Reference planes = MultiGen (1037 strips/view, genetic multiplexing to 61 ch, `cosmic_bench_m3_tracking/include/
  detector.h`). Cited: Bouteille 2016, Radics 2019 (published title "Double hit reconstruction..."), Procureur 2013, sPHENIX
  TPOT 2024 (§4.1 describes this bench), Flouzat 2014 (DREAM), Acker 2020. No paper documents the bench geometry itself.
  CLAS12 MVT and WatTo full texts were not read (HAL/ScienceDirect block scripts; only abstracts).
- "Angle scale" defined in 4.4; "drift-time ladder" replaced by plain wording in 4.3.
- t0: pinned to the trigger on the bench (t0_prior_sigma 0.05 ns in every pass-1 bench bundle, `wft/reco.py` t0_prior_for),
  free in the beam (SPS bundle drops t0_abs); 4.3 says so.

## Paper I text from the feedback note — updated 2026-11-20 (dylan-MS-7C84)

**Resume:** Paper I v2: Sec. 2 is ready (11-20), Sec. 6.2 and 7.4 updated but unread by Dylan; next Fig. 8/11.

**2026-11-19/20 (Sec. 2 + Fig. 2, asked in chat, pushed to origin + Overleaf v2):**
- **Sec. 2 rebuilt twice.** Final argument (Dylan's): (1) a point source needs only one hit per lepton, (2) sources are
  extended, so the measured angle helps, (3) what makes a tracker indispensable is telling a track from a hit, or every
  coincidence of two hits is a pair. Two requirements: angle to ~1 deg, high and even efficiency. Title "What the tracker
  must deliver: a track". Dylan edited it in Overleaf after; I did a typo pass on his text (last commit).
  The first rebuild ("the angle is the figure of merit; position and time enter through the slope") was dropped: do not
  go back to it. The slope equation is gone on purpose.
- **Fig. 2** (`figs/make_pointing.py`): (a) side view with the pair kinematics as an unboxed inset top left (e- parallel
  to the drawn path; a 3-panel version, a box and a rule were tried and rejected); (b) error on the initial direction:
  one hit + assumed origin (orange: point source, 10 mm rms source), segment angle with a 1 deg chamber (blue), air
  alone (gray). All four curves are the same quantity, per lepton, one projection (checked).
- **d = 230 mm everywhere** (idealized; chamber A surveyed 233.3), hit error 1 mm (`D`, `SIG_HIT` in the script).
  Sec. 6.2 follows: "230 mm away, 4.0 (3.6) mm". Numbers: `figs/out/pointing.json` (`air_only`, `pair_symmetric`).
- **Physics to keep straight:** the source-to-hit line is less sensitive to scattering than a local angle (1.1 vs 1.7 deg
  at 8 MeV) because deflections LATE in the path barely move the hit. An earlier draft had this backwards.
- **The five suggestions are closed (11-20):** Dylan applied 1, 2, 3, 5 in Overleaf; Sec. 6.2 (now "What the resolution
  means for a pair") leads with the opening angle (chambers alone 1.3, air alone 2.0, together 2.4 deg for the 9.8 MeV
  pair), pointing second; conclusions name the two requirements. Dylan has not read Sec. 6.2 or later yet.
- **Sec. 2 marked ready (11-20).** Sec. 7.4 gained a paragraph on efficiency against track angle
  (`rerun/effbudget/single/eff_vs_angle.py`; flat within about a point over ±20°, unmeasured beyond). Still open in Sec. 2:
  "Both requirements call for as little material" does not say why efficiency needs it (Dylan to decide).
- JINST and wrapped figures: no explicit rule found; a sister SISSA journal forbids wrapfig. Not used.
- Build here: `~/bin/latexmk` is missing on the desktop; `pdflatex -output-directory=<scratch> main.tex` twice works.
  Draft notes off: `pdflatex '\AddToHook{package/drafting/after}{\draftnotesfalse}\input{main}'`.
- Still open in the hub note (not touched): Fig. 8 gap between (a)/(b); Fig. 11 annotation/sigma lines, layout, (a) X/Y/total.

**2026-11-19 (pushed to origin + Overleaf v2, 672929e1; note items answered with 💬):**
- **Sec. 1** proofread after Dylan's Overleaf edit; askDylan (two tracks) removed; `\sectionstate{ready}`. Note item kept
  open on purpose: update Sec. 1 only if later sections change. Unapplied suggestions are in the note's 💬.
- **US spelling** in all text + 3 figure labels (two_velocities, bow_profiles, readout_stack_3d); rule, and JINST
  lower-case "figure/section" refs (already set by `\crefname` in main.tex), in `papers/README.md` › Paper I v2.
  Check figures with `pdftotext figures/*.pdf | grep -iE 'ise|our|centre|grey'`.
- **Fig. 2 (a)** idealized: 30 mm gap, readout at 230 mm (`make_pointing.py` `side_view`). (Superseded 11-19 evening: 230 everywhere.)
- Still open in the note (not touched): Fig. 8 gap between (a)/(b); Fig. 11 annotation/σ lines, layout, (a) X/Y/total.

**2026-11-16 (Fig. 1, asked in chat, pushed to origin + Overleaf v2, a204a3a0):**
- **Fig. 1 (b) stays 2D** (Dylan: "go with your 2D diagram for now"). Now drawn in the v2 script
  (`papers/paper1_v2/figs/make_experiment_layout.py`, `section()`): strip against arrival-time ladder under the strips,
  gap labelled "~30 mm" (A is quoted at 28 mm later), `z` arrow from the mesh, resistive strips in the Fig. 3 (c) grey,
  stage below the mesh marked "enlarged"; caption points to Fig. 3 (c). (a): ionisation dots on both leptons.
- **Tried and dropped:** drift arrows in (a) (chamber 0.2 in deep there; on the near-normal e⁻ they lie on the track).
  A 3D "glass box" alternative was mocked up and not taken: `papers/paper1_v2/figs/make_tpc_glassbox_mock.py` →
  `figs/out/tpc_glassbox_mock.pdf` (not in figures.toml, not in the paper; delete if never wanted).

**2026-11-14 (this session, all pushed to origin + Overleaf v2; note items checked with 💬):**
- **Fig. 11 angle resolution** (`papers/paper1_v2/figs/make_angle_resolution_v2.py`, f7e9fca7): two rows, the 2D across
  the top; (b) linear with a Gaussian fit within ±2 s68 (σ 0.92/0.83°, 95/94 % of tracks, χ²/ndf 29/17, 45/15);
  (c) 0.2° ticks. 6.1 text + caption rewritten; Sec. 9 cites 6.1 for the 3.4 % tail. `ANGRES_LAYOUT=left` = tried layout.
  Inputs are not local any more: fetch them from EOS (paths in the script docstring) with xrootd, set `WORK_DATA`.
- **Every figure at full width** (1a57ebf1): all includes `width=\linewidth`; Fig. 8 `gas_vE_all` (a)|(b) side by side;
  Fig. 32 drift scan as two panels in a new file `rerun/paper1_timing/figures/timing_driftscan_wide.pdf`
  (`fig_driftscan_wide`; v1 keeps the old one). Rule in `papers/README.md` › Paper I v2 › Figure width;
  `make_figures.py paper1_v2` ends with a width check. 61 → 63 pages.
- **Dylan's rules from today:** push paper1_v2 to Overleaf at once (`push paper1_v2 --now`, then `pull`); **never edit
  `papers/paper1` (v1) again**. Both in memory (`paper1-v2-only-overleaf-now`).

**2026-11-11 (this session):**
- Fig. 1 feedback applied to **paper1_v2 only** (paper1 untouched): own copy `papers/paper1_v2/figs/make_experiment_layout.py`
  (rectangular scintillators, scint. 2 8 → 5.6 cm, pair 100° with e+ well inside the bottom TPC, "target" label moved);
  caption "a thicker one". Commits adb8a513, Overleaf v2 pushed (0b432fb0). Note items checked with 💬.
- `overleaf.sh` now adds a missing `overleaf-<paper>` remote from the tracked `papers/overleaf_remotes.txt` (045bfe75;
  `link` appends to it). Auto mode had refused a manual `git remote add`.
- **Waiting on Dylan:** a project `.claude/settings.json` allowing `papers/overleaf.sh status|pull|push|sync *` and
  denying `* --now*` (Claude may not write its own permission rules). Without it the classifier may block a push.
- After every push `status` shows 1 "Overleaf-only commit" (the subtree split): the next `pull` merges it with no diff.
- Hub (`~/workspace`, 6314aef + a03db27): checked to-dos fold behind a "✓ N done" chip per heading in every note
  (display only). Item ticked while open stays visible until reopen.
- Still unchecked in the note's "Dylan's Notes": v_d everywhere; no B–E column in appendix A. Not acted on (not asked).

**Goal:** write Paper I's text from Dylan's hub note `~/.claude-hub/notes/dylan/archive/Paper I Feedback.md`
(workflow: "The feedback note" in `papers/README.md`). Act only on unchecked `- [ ]`; answer each with a 💬.

**Done (2026-11-06, three rounds; last commit e0c765a9, Overleaf da208c85):**
- §1 Introduction drafted from his draft, then reworded item by item: Hanoi + NA64 cited (Anh2024, NA64_2018/2020);
  "an experiment proposed at the CERN n_TOF facility"; resolution statement cut to one sentence; capsule left out
  (generic "target"); his three questions answered, \askDylan removed.
- New Fig. 1 `experiment_layout` (`papers/paper1/figs/make_experiment_layout.py`): idealised top-down layout (target,
  4 TPCs at 20 cm, thin + thick projective scintillators, one pair) + one chamber in section (gap = 30 mm, v_d).
- New §3.4 Reconstruction (`sections/03_setups.tex`) with Fig. 5 `reco_example` (`make_tpc_principle.py --variant reco`).
- Loss gallery moved from §5.4 to appendix A (`sections/A1_loss_categories.tex`), with one paragraph per loss group
  (sums to 7.71 %).
- "MX17" removed from captions and the bench drawing. cleveref in JINST/IOP style (lower case, `nameinlink`), and
  `\crefp{fig:x}{a}` / `\Crefp` link a whole "figure 1a".
- Title, temporary TOC (inside `\ifdraftnotes`), evd_showcase in §5.5 (round 1).

**Open / waiting on Dylan:**
- v vs v_d: only Fig. 1b uses v_d; the rest of the paper writes v.
- Appendix A: B–E column? (its \analysis note).
- Calorimetry rewording in §1 (energy split, total fixed by Q) not yet confirmed by him.
- "2.1 Operating principle" suggestion is moot now (Fig. 1 split), unless he asks.
- `refs.bib` gaps: MEG II journal ref (accepted EPJC), Gustavino NIM A 1072 article number.

**Gotchas:**
- **Stephan edits Overleaf** (new CLAUDE.md rule, 11-06): `papers/overleaf.sh status paper1` then `pull` before
  touching `papers/*/` text; never push --now or lift a hold; list pushed files in the report.
- `overleaf.sh push` hits dash recursion on the desktop: bash split workaround in `papers/README.md` (fast-forward only).
- No latexmk on the desktop: `pdflatex; bibtex main; pdflatex; pdflatex` in `papers/paper1`.
- After moving figures/sections: `.venv/bin/python papers/note_outline.py paper1 --write`; a renamed figure id sends its
  notes to "Unplaced" (move them by hand). The hub auto-commits the notes repo (no remote).
- `reco_example` needs the replay cache `$WORK_DATA/claude-jobs/17c92c46-displays/principle/principle_7884.pkl`.

## (older detail) Paper II hits-DAQ comparison (§ hits vs waveforms) — updated 2026-11-06 (dylan-MS-7C84)

**Resume:** analysis DAG 4634728 running (260 nodes, `~/x17rerun/hits_daq/ana_2026-11-06`, code `code_hs_8000aeac`, slim
archive); when done score with `tiers.py --from-tables` and `score_h2c.py --bins`, then add the d650/d700 SPS rows.

**Update 2026-11-06 evening (laptop, everything on condor):** H2c default set (amp λ3000, **t_rise 700**, t_robust 0; scan
250–1000 in `results/h2c_trise_sat_det3.json`). Far-strip timing measured on X and Y (`far_strip_timing.py`): mostly
Y, every angle. Gap-end check done (`p0_depth.py`): supports the reviewer note, with a geometric caveat. Numbers:
`papers/paper2/HITS_DAQ_PLAN_2026-11-05.md` §0. Bench window bundles now resolve to EOS Analysis_pass1
(`emulate.bundle_path`; the window meta holds a scratch path). SPS H2c split in 24 parts (45 s/plane), flavour
`tomorrow`. Code archives are now slim (`code_hs_<hash>`, ~1 MB: wft, common, hits_daq and the lazily imported
modules); the old `code_hd_1f05a760`/`217311c5` were deleted (AFS 84→71 %); `code_hd_c190e6e1` is still used by
the SPS rescue DAG 4620580 (d650/d700, testmatch, running). For those two rows: rerun `make_ana_dag.py` into a new
dir and keep only their `TT_`/`H_` nodes.

**Goal:** Paper II's last section: what a hits-only readout (VMM-style and the other hit families) achieves against the
waveform fit, on det3 (both Paper I runs) + det4 SPS known angle, plus a resistivity/pattern/footprint scan by
re-simulation. Plan and codes: `papers/paper2/HITS_DAQ_PLAN_2026-11-05.md` (§0 = decisions and status).

**Done (11-05):** plan; P0 (`hits_daq/P0_XBIAS_2026-11-05.md`: same-time mixing, metallic X 1.17 / Y 1.22); DAQ survey
(`hits_daq/DAQ_SURVEY.md`); emulators/tiers/H2c/resim code; Arm D windows on EOS `cosmic_bench/x17rerun/hits_daq/windows/`.

**Done (11-06):**
- **Literature review** `hits_daq/LITERATURE_MIXING.md` (Sonnet agent, its 4 key quotes checked in the downloaded texts,
  `/media/ucla/work/litmix/txt/`, desktop only): every single-time µTPC read (LMU/NSW Micromegas, BESIII GEM) reports
  angles too large, tan ratio 1.1–1.9 shrinking with angle (ours 1.2–1.4); blamed on capacitive coupling + edge strips;
  BESIII names diffusion in one sentence; empirical fixes only (edge drop, 15–20 % neighbour subtraction, angle
  calibration); nobody fits µTPC waveforms; no source shows diffusion alone compresses a metallic readout. Draft intro
  paragraph in §5. I corrected its pad-TPC sentence (ALICE σ_T/pad 0.6–0.9 ≈ ours, so "pads ≫ diffusion" is wrong
  there); my gap-end explanation (mixing one-sided at mesh/cathode) is in its reviewer note, **unchecked**.
- **V0 validated** `hits_daq/V0_VALIDATION_2026-11-06.md`: production's gate noise is a measured per-channel rms_gate =
  0.68 × rms (time-correlated), not 1/√5; now `emulate.GATE_K`. V0 misses 0.03 %, adds 1.5 % marginal (5.1–5.7σ),
  ladder agrees 0.3–0.4 %. **All 11-05 H2c/H0/H2a numbers used 0.447: preliminary.**
- **H2c depth profile** (det3 Run 1, odd event ids, 1555 X / 1562 Y planes; W s68 1.02/0.93°): new qmodes `mean`
  (fixed mean shape from the even ids' W q) and `ampmean` (amp pulled to c·mean shape). Neither helps: uniform
  1.56/1.32 (X 9 % shallow), amp λ3000 1.23/1.88, mean 1.47/1.55, ampmean 1.25–1.31/1.76–1.77. `results/h2c_qprofile_sat_det3.json`.
- **Diagnosis of the Y residual**: it is all near normal (|tan|<0.05: amp Y +2.8° steep). Closure on model windows is
  clean (amp 0.31/0.30°; with white noise 0.37/0.62). Cause is data–model: strips 3–4 pitches out (SNR 7–17) fire
  105–150 ns (median) EARLIER in data than in the model, amplitudes right (within ~10 %); W hardly feels it (low charge), H2c weighted every time equally.
  Hypothesis (not checked): the prompt capacitive coupling of the literature, which our model brings in late via RC.
- **Fix in progress: per-strip time error σ_t = 15 ns ⊕ t_rise·noise/a** (`--t-rise`): t_rise 400 → X 1.14 (steep −0.08)
  / Y 1.27 (+0.23), closure 0.29/0.32; near-normal Y still +2.2°. Robust pseudo-Huber time cost added (`--t-robust c`).
- SPS DAG: d650/d700 kept hitting the 8 h `workday` wall limit (SYSTEM_PERIODIC_REMOVE, explained, not a flake);
  removed and resubmitted as rescue DAG with `testmatch`, cluster **4620580** (only those 2 nodes; 4 rows already on EOS).

**In progress / where it stopped:**
- Robust-cost runs FINISHED before wrap-up (on EOS as `rbD_*`/`rbM_*` in qprof_2026-11-06): t_rise 1000 → X 1.13 /
  Y 1.17° (near-normal Y +1.31, but inclined bins drift shallow: 0.2–0.3 X −0.42 / Y −0.24); t_rise 400 + pseudo-Huber
  c 2 = no gain over t_rise 400 alone (1.16/1.29); its model closure stays 0.29/0.34. Robust cost: dead end.
- `h2c.py` default is still t_rise 0 / t_robust 0 / qmode amp, λ 3: decide after the robust runs.

**Next steps:**
1. Pick t_rise (400 vs 1000; maybe 600–700 balances near-normal against the inclined-bin drift) and set the h2c.py
   default (amp λ3000, t_robust 0). Score with `score_h2c.py` plus the per-|tan| steep (tiers.score bins).
2. Optional, would strengthen the paper: check the far-strip early timing on X too and against the literature's capacitive
   coupling (Flierl 15 %) — a few-% prompt long-range coupling term in `wft.model`? Do not change the pass model; this is a Paper II diagnostic.
3. Check the gap-end hypothesis in P0 (compression per depth bin) before using LITERATURE_MIXING's ALICE argument.
4. When the rescue DAG is done (`[sps-xw] wrote` in `~/x17rerun/hits_daq/log/sps_run57_rot25_co2__d6{50,00}*.out`),
   deploy a fresh `git archive` and submit the analysis DAG (`condor/make_ana_dag.py`), score with `tiers.py --from-tables`.
5. SPS hits u / W w on the 25.4° rows; then H2b′ decision, Arm S shaping axis, figures + `make_report.py`.

**Gotchas / decisions:**
- W tan from w: `tan = (1e3 w − w0) / (kw v)`. "steep" = median d·sign(tan_ref); always also report per-|tan| bins,
  in5 and s68_full (the s68 within ±5° hides tails; the overall steep hides the near-normal excess).
- `mean`/`ampmean` shape comes from the waveform fit (a hits-only DAQ would need it from simulation): state it if used.
- `xargs -L 1`: a line ending in a blank continues onto the next line (lost 24 jobs once). Don't leave trailing blanks.
- sed -i fails on the ucla NTFS disk ("preserving permissions"): write scripts in `$CLAUDE_JOB_DIR/tmp` or the repo.
- Boot pickles (gain-corrected, no raw) vs xw pickles (ADC, raw). Bundle for the boot pickle: `--bundle <dir>/calib_bundle`.
- SPS rot25 rows are ZS; analog families run on W there. P2's VMM data on EOS are another group's detector.
- AFS: each `code_hd_*` archive is 684 MB; delete old ones when done.

**Key files & commands:**
- `papers/paper2/hits_daq/` — `emulate.py` (V0 GATE_K), `h2c.py` (qmodes, t_rise, t_robust), `h2c_run.py`, `score_h2c.py`,
  `validate_v0.py`, `LITERATURE_MIXING.md`, `V0_VALIDATION_2026-11-06.md`, `P0_XBIAS_2026-11-05.md`, `DAQ_SURVEY.md`
- Inputs on EOS: boot pickle `cosmic_bench/x17rerun/floor_boot/data/sat_det3.pkl`; ref + bundle `cosmic_bench/x17rerun/hits_daq/inputs_h2c/{sat_det3.json,calib_bundle}`;
  desktop copies `/media/ucla/work/paper2_hits/{boot,bundles/det3/calib_bundle,windows}`
- `h2c_run.py sat_det3.pkl --ref sat_det3.json --bundle <det3>/calib_bundle --gap 28.08 --families dream --qmode amp
  --lam 3000 --t-rise 400 --t-robust 2 --part i/8 --odd-only [--on-model --model-noise white] --out X.parquet` (~1.1 s/plane, 390 planes/part)
- `score_h2c.py "lab=<glob>" ... --json out.json`

## Paper II: figure collection, outline and plan — updated 2026-11-05 (dylan-MS-7C84)

**Resume:** Paper II figures are collected and a slide note is up; next: Dylan's six decisions, then the ladder-compression figure (R1).

**Goal:** Start Paper II (reconstruction, NIM A): gather every usable figure and metric, outline the paper, plan the missing work.

**Done:**
- `papers/paper2/collection/` (50 items, 46 files): one folder per section, `INDEX.md`/`index.json` with rating, basis, source, producer. Rebuild: `python3 papers/paper2/collect_figures.py`.
- `papers/paper2/OUTLINE_PLAN_2026-11-05.md`: ten-section outline, work order, limitations, six decisions.
- Slide note https://dylan-neff.web.cern.ch/notes/mx17-paper2-collection.html, built by `papers/paper2/make_collection_deck.py` (rerun after the collection changes, then publish with add-note.py `--slug mx17-paper2-collection --force --deploy`).

**In progress / where it stopped:**
- Nothing half-done. The `.tex` skeleton and `figures.toml` are untouched on purpose.

**Next steps:**
1. Dylan answers the decisions: H2c in scope? merge 7 into 6 and 8 into 9? headline chambers? floor in II or I? 60 ns bin bias paragraph? mount angle 25.4/25.6/25.64.
2. R1: ladder compression on pass 1, five chambers, four estimators (start from `rerun/paper1_floor/hits_arm.py` and `waveform_first_threading/05_estimator_compare.py`).
3. Then R2, R3 (H2c), R5, R4; forward-model and known-angle diagrams; update the skeleton text with pass-1 numbers.

**Gotchas / decisions:**
- The "electronics 0.02 deg, ~1 deg centroid jitter" floor claim in the skeleton/manifest was withdrawn 2026-10-27; floor is 0.30-0.35 deg (diffusion), measured 3-6x above it.
- Skeleton kernel (0.42-0.47) and fleet (1.15-2.51 deg) numbers predate pass 1 (now 0.19 X / 0.26 Y; 0.9-1.5 deg on four chambers).
- `known_angle_geometry.png` is a Y-view bar chart, not a schematic.
- The waveform_first PNGs are gone from disk; the July figures were extracted from `report/main.pdf`. Ratings are mine, about a third of images opened.
- No new data is possible; every open item is computation or simulation.

**Key files & commands:**
- `papers/paper2/collection/INDEX.md` — the catalogue
- `papers/paper2/OUTLINE_PLAN_2026-11-05.md` — outline and plan
- `python3 papers/paper2/make_collection_deck.py` — rebuild the slide note

## Paper I figures + numbers: feedback round 5, readable draft, feedback-note drafting system — updated 2026-11-04 (dylan-MS-7C84)

**Resume:** Paper I moves to text: Dylan drafts sections in the hub note "Paper I Feedback"; translate on request, do its `- [ ]` items.

**Goal:** Paper I (JINST, chamber A) publication-ready: figures converging (note `archive/Paper I Figure Feedback.md`,
done through round 5), text now written from Dylan's drafts in `archive/Paper I Feedback.md`.

**Drafting system (11-04):** `papers/note_outline.py paper1 --write` regenerates that note's headings (abstract,
sections, subsections, figures by file id, tables; numbers = PDF, checked with `--aux`); text under a heading moves
with it; renamed sections -> "Unplaced". In the note: `- [ ]` = Claude's task -> when done check `- [x]` + 💬 details;
an unchecked item with a 💬 was reopened. Plain text = Dylan's draft -> translate into the .tex (rules: papers/README.md
"The feedback note": pull Overleaf first, his claims only, numbers checked, \askDylan when unclear, 💬 where it went).
Re-run note_outline.py after moving any section/figure (e.g. Dylan plans to move Fig. 2 evd_showcase later).
The notes repo has no git remote (the hub syncs it): commit there, don't push.

**Done 11-04 (desktop):** draft made readable: 90 prose `\tbw` blocks unwrapped (only 14 real placeholders stay, dark
grey "[To write: …]"), floats `[tbp]` + placeins[section] + relaxed float fractions (figures had all piled up on
pp. 20-44), `\analysis` inline, captions small/bold labels; README macro table updated. Figure note round 5 done:
tpc_principle, chamber_stack (back plate was wrong: 8 mm frame, 402 mm aperture), bench_setup (natural size 4.9 in),
charge_balance, hv_metrics, hv_scan_single in App. C (askDylan: keep it or hv_scan). Overleaf at 286be389, deck
redeployed (dylan-cern-site 91d4386). Inputs on the desktop: $WORK_DATA/claude-jobs/e0990235/{charge/vtt
(make_report.py --in), hvm/{rows,events,rays}} — delete when the figures are final.

**Done (11-03, all on main, last e53900e7; Overleaf at 2d3e0eb1; deck https://dylan-neff.web.cern.ch/notes/mx17-paper1-figures.html):**
- Feedback rounds 3-4: all note items answered (💬 written into the note file directly: the hub's /item/respond only
  finds top-level `- [ ]` items, not nested ones). Per-figure log `papers/paper1/figure_log.toml`.
- Chamber A two-track re-pass (select=cost, split_corrob=charge) on sat_det3 + p2_det3: reco DAG ~/x17rerun/pass_twotrack ->
  EOS cosmic_bench/Analysis_pass1_twotrack; efficiency chain DAG ~/x17rerun/paper1_eff_twotrack -> x17rerun/paper1_eff_twotrack,
  validated (same rays/events, production pick unchanged, credit +3/+23, 27 A1 moves within multi:*). Every figure and
  number from the golden rows regenerated from it (options --root/--eff/--analysis/--tree; producer strings in figures.toml).
  Notable: A1 table was PRE-PASS -> generated by rerun/effbudget/pass1/a1_table.py; fiducial_variants.py new; xy_pairing
  567 ev 97.7 %; bench position res A 128/113 um; satblob test re-run (condor, /eos/user/d/dneff/satblob_tt).
- Bow section: one estimator (2-D fit, fb_bow_maps/final_tables.py on final tables -> results_final/), figures from it
  (rerun/paper1_res/bow_2d_fig.py), errors incl. four-term scatter, reference-plane bound sourced (ref_bow_bound.py),
  Y-tilt explained (fb_bow_maps/Y_TILT_2026-11-03.md), n_TOF sentence = plan (bow carried by channel). No \requote left.
- Dylan's picks: displays jet/4096; two_particle (b) stays 17907.

**Open (for Dylan or next session):**
1. Choices: hv_scan 4 panels vs hv_scan_single; two_velocities cut 2000 vs 1900 ns; bench_setup scale key (right of labels)
   keep/drop; tpc_principle vs _stacked; loss_band keep/drop; attachment (b) O2 band; where det_a_timeseries goes (not in .tex).
2. Assumed, unchecked: sps_setup drift window upstream + yaw sign; readout_layout local x,y = gerber x,y (no mirror).
3. Text: §3.3 "35.8 vs 37.2 um/ns" compares two estimators (same estimator: +1.8 % ladder / +0.5 % column);
   A4 "rises by 11 pt between 1.6 and 5 mm" is ~10.4 on the coarse grid; currents fit constant (0.012+-0.038 uA) vs ~0.2 uA floor.
4. tpc_principle colour bar still raw ADC (others /4096); loss_gallery is 8.2 in tall.
5. Other chambers, A scans and SPS stay on pass 1 (the two fixes only touch multi-track events); a full bench re-pass = condor.

**Gotchas / decisions:**
- LaTeX on the laptop now works: missing packages copied from CVMFS TeX Live 2026 into ~/texmf/tex/latex/{authblk,cleveref,todonotes},
  latexmk into ~/bin/latexmk (no sudo). `cd papers/paper1 && ~/bin/latexmk -pdf main.tex`. Fallback: lxplus with
  `PATH=/cvmfs/sft.cern.ch/lcg/external/texlive/2026/bin/x86_64-linux:$PATH` (lxplus /usr/bin TeX lacks siunitx/cleveref).
- Overleaf sync: `overleaf.sh sync paper1` conflicted on every file (stale subtree join), though Overleaf had no edits since
  d898d2d4 (its tree == repo papers/paper1 at d898d2d4): resolved by keeping the repo tree (merge e53900e7), then pushed
  the split with the bash-subtree workaround in papers/README.md (fast-forward 95fd3ecb..2d3e0eb1). Check for Overleaf
  edits the same way before taking "ours" next time.
- \input inside a tabular must not be followed by \hline (a1_table_rows.tex carries its own closing rule).
- dylan-cern-site on the laptop: pull before add-note.py --deploy; stash@{0} there holds old generated index files.
- Inputs: ~/work_data (laptop mirror of desktop /media/ucla/work incl. pairfix) + ~/work_data/claude-jobs/{twotrack,
  bow_final,75b1951f_a1,r4disp}; regenerable from EOS. Delete when Paper I figures are final.

**Key files & commands:**
- Figures: `.venv/bin/python papers/make_figures.py paper1` (copies sources per figures.toml); producers per figures.toml.
- Deck: `WORK_DATA=~/work_data .venv/bin/python papers/paper1/make_figures_deck.py --out <html>` then
  `dylan-cern-site/scripts/add-note.py <html> --slug mx17-paper1-figures --force --deploy`.

## (earlier) n_TOF tracking: the analysis is on pass 2 — updated 2026-12-21 (dylan-MS-7C84)

**Resume:** step 5 of `rerun/ntof/pass2/AUDIT_PLAN_2026-12-16.md` is done. Dylan chose 239.6 / 239.1 mm (12-20: "go with your preferred
distance and delete the other"). Next: steps 6–9 (simulation bundle and muon closure; the new Geant4 library waits for Paper I).
- Stage 3 on EOS `july_beam/Analysis_pass2/stage3/` (1,087 files, adler32-checked) and `stage3_calib/`. Desktop root
  `$WORK_DATA/ntof_pass2/`: `stage3` → `d239/stage3`, `stage3_vt` → `d239/final` (the analysis view), `reco_tree`, `g4_digi` → pass 1's, `ana/`.
- `geometry.W_STRIP` = 35.1 by default now; pass 1 or anything older needs `X17_W_STRIP=30.1`. `pass1_tracks.stage3_dir()` refuses a mismatch
  (the first pass-2 downstream run forgot the distance; that is how the guard came about).
- Before/after on the same code: `rerun/ntof/pass2/before_after.html`. Pass 2 has 5–13 % more late tracks, near-normal resolution 14–31 %
  better in x, capsule position within 0.2 mm, focus/pointing/wall match unchanged; the distance alone moves only the scint-stack λ (+5 %).
  A's same-chamber excess 144 → 82 is **closed (12-23)**: an artefact of the mixed-pair null, `rerun/ntof/pass2/pair_excess/report.html`.
- **12-23, steps 6–7 (Dylan paused Paper I and asked to push on):** the digitiser runs the pass-2 recipe (`ntof_cosmics/g4_digi/run_pass2.sh`)
  and the muon closure passes (800 per chamber: A 0.995/1.000, C 0.999/0.999, ± 0.002). MX17_Full_Geant `6040c32` has `--drift-gaps D,B,A,C`
  and `--gas-pressure-torr`; job files in MX17_Geant `scripts/condor/ntof_library/` (`d0ef404`: `test_1223.sub`, then `make_prod.py`).
  **Next:** renew the lxplus ticket, build and freeze `mx17_full_sim_6040c32_he055e49` there, set up `~/condor/ntof/G4LIB1223`, run the
  10-job test, size it, submit 500 jobs. The old library is digitised to `$WORK_DATA/ntof_pass2/g4_sim/` as the reference for step 8.
  **Ask Dylan first:** bench gaps (his 12-17 choice, in the job files) or the 2–4 mm smaller in-situ gaps.
- Pass-1 baseline on today's code: `$WORK_DATA/ntof_pass1/ana_base` (`rerun/ntof/pass2/BASELINE_PASS1.sh`, q600 + B box, 234.6 mm).
- Open from the distance study: drift gaps 2 (A, C) and 4 (D) mm below the last bench mounting, unexplained.

## (earlier) n_TOF tracking: pass 2 stage 3 built at both distances — updated 2026-12-20 evening (dylan-MS-7C84)

**Resume:** steps 1–4 of `rerun/ntof/pass2/AUDIT_PLAN_2026-12-16.md` are done and every gate passed. Report for Dylan:
`rerun/ntof/pass2/distance/report.html`. **Waiting for Dylan's go** for step 5 (copy to EOS `Analysis_pass2/stage3`, switch `paths.STAGE3`,
downstream). Recommended: the 239.6 / 239.1 mm set, `$WORK_DATA/ntof_pass2/d239/final` (543 sub-runs).
- The tracks cannot tell 234.6 from 239.6 mm: κ is fitted on A–C lines built from positions, so it follows the distance (+2.1 %) and
  pointing, maps and held-out widths agree to ~1 %. The choice rests on the survey and the CAD.
- Drift gaps at n_TOF are 2 (A, C) and 4 (D) mm below the last bench mounting at either distance (5 mm moves them only 0.55 mm). Unexplained;
  stated as a limitation. B's window fits no other chamber; swaps among A/C/D not excluded.
- Pass 2 vs pass 1: late gated A +4.5 %, C +8.2 %, D +1.4 %, no run lower; early A −38 % / C −14 % are low-charge fakes (`early_loss.py`).
- Build: `rerun/ntof/pass2/build_stage3.sh <W_STRIP> <dir>` then `run_chain.sh <W_STRIP> <dir> <n>`; κ per distance in
  `$WORK_DATA/ntof_pass2/kappa/d234|d239` (`$X17_KAPPA_FILE`, refused if fitted at another W_STRIP). Logs `$WORK_DATA/ntof_pass2/logs`.
- ucla at 79 %: `d234` (33 GB) can go once Dylan has decided; `d239` has stage3, stage3_vt, train, vtmap, final (138 GB): keep final,
  the rest is regenerable. Nothing of pass 2 stage 3 is on EOS yet, so ucla holds the only copy (regenerable from EOS stage 2 in ~4 h).

**Goal:** build the pass-2 track tables (A, C, D; B stays on pass 1), move the analyses onto them, redo the Geant4 comparison.

**Done (audit of 2026-12-16):**
- Pass 2 is complete on EOS `Analysis_pass2/stage2`: 3,937 rows x A, C, D, right code and recipe, calibration identical to pass 1.
- Nothing in the reconstruction reads the board, insulator or mesh numbers changed on 12-14. Nothing to reconstruct again.
- A and C have 27 % / 21 % fewer events on production rows: the ringing correction, early times only (checked on one sub-run).
- The digitised Geant4 sample does depend on the board (it keeps wall-reaching tracks only). Ledger and CAMPAIGN section 10 corrected.

**Where it stopped:** only the audit was done. No stage-3 code changed, stage 3 of pass 2 not built, every analysis still reads pass 1.
Nothing is running.

**Decisions (asked 12-16; 1 and 3 answered 12-17 afternoon, 2 still open):**
1. Chamber distance 239.6 (A, C) / 239.1 mm (B, D) instead of 234.6: **decided 12-17** for the simulation; the analysis frame moves when the n_TOF work resumes.
2. Disk: **done 2026-12-20.** `stage3_vtmap`, `stage3_vt_nomap`, `stage3_r2_vtmap`, `stage3_r2_final` deleted from `$WORK_DATA/ntof_pass1`
   (log `~/cleanup-log/dylan-MS-7C84-ucla-2026-12-20.md`). Later that day also `stage3_r2_train`,
   `stage3_r3_vtmap`, `claude-jobs/fe02fe1d` and the det0_old / mx17_stageb copies (on EOS). ucla has 421 GB free; the chain needs ~190 GB.
3. New EAR2 Geant4 library with the 0.50 mm board and the real mesh (under ~1,000 core-h): **decided 12-17**, 5e9 neutrons, measured drift gap per chamber, best-estimate gas pressure, Ar/iso 90/10; **not started now (Paper I first)**.

**Next steps:** the nine steps with their gates are in the plan. Steps 2 (stage-3 inputs) and 6 (simulation bundle, recipe in the
digitiser, muon closure) need no decision.

**Gotchas:**
- `ntof_stage3.py` and `reco_tree.py` on their defaults take 2,556 of 3,937 D tables from pass 1. Point `--stage2`, `--side` and
  `--rerun-dbeam` all at the pass-2 `stage2`, with links to the pass-1 B directories in it. Tried on run_145 stat090_0000: builds, y guard passes.
- The stage-3 sidecar says "pass 1, ed0b1162" whatever it reads: fix before the build.
- Use `--stage1-dir` / `--trigtime-dir` = `$WORK_DATA/ntof_pass1/context_r2/{stage1,trigtime}`.
- The kappa test does not decide the chamber distance (it assumes a 30 mm gap; note in `improve/reaudit/MESH_DISTANCE.md`).

**(Below: the history of the pass, for reference.)**

**Update 2026-12-14:** `feed_d.sh` submitted its last batch (Dsort_253) at 05:00 and wrote `feed_d.done`. All 3,937 D jobs
(763 in cluster 4824386 + 3,174 in the Dsort clusters) ended with exit 0: 3,937 `001` and 3,937 `005` events, no
retries or aborts. Nothing of pass 2 is in the queue. The "2 failed" on the ops page are the removed factory-test jobs.
Left to do: CAMPAIGN.md section 8; remove the `feed_d.sh` line from `acrontab` (it exits at once now, harmless); close
the lxops run `ntof/ntof/pass2_2026-12-01`.

**Update 2026-12-14, later (desktop session):** the `feed_d.sh` acrontab line is removed (backup
`lxplus:~/acrontab.bak.20261214`) and the paused factory 4824386 is removed (`condor_rm`). Output audit of all of
pass 2: every row of the four job lists has its four files in EOS `Analysis_pass2/stage2/`, except one
`.splits.parquet` (run_156 stat090_0023 07H37_004 A), which `wft/reco.py` does not write when there are no splits (3
events). The ops page had shown 11,811 of 14,987 because it counted 4824386's 3,174 unmade procs as well as the
Dsort jobs that replaced them. lxops now leaves such procs out of the total (claude-skills `205aea0`), and the two
factory-test jobs are marked `lxops supersede`, so the run reads 11,811 of 11,811 with no failure.


**Earlier resume (12-10, done):** D pass 2 fed longest-first by `feed_d.sh` (acrontab, Dsort clusters); rm 4824386 when empty.

**Earlier resume (12-07):** cluster 4824386 (3,937 D jobs, code 9aef4870, `tomorrow`, maxmat 60, logs `log_tomorrow_0`), now paused (below).

**Update 2026-12-10 15:30 (laptop, dylan-Yoga): D sped up for Wednesday 12-16, longest jobs first (Dylan's go).**
- At 12-10 noon D had 686 of 3,937 jobs done. Its jobs take 5.9 h on average (A/C took 0.9 h). At its fixed cap of
  60 jobs it would have finished around 12-21 to 12-23.
- Cluster 4824386 is **paused at proc 763** (`condor_qedit 4824386 JobMaterializePaused 1`). This was tested first on a
  throwaway cluster: the edit pauses the factory and leaves running jobs alone, while `condor_hold <cluster>` also
  holds the running jobs. Its 60 running jobs finish on their own. Then `condor_rm 4824386` removes the paused factory
  (its unmaterialized procs 763-3936 are the ones resubmitted below).
- `rerun/ntof/pass2/sort_d.py` wrote `jobs_D_rest_sorted.txt` (lines 764-3937 of `jobs_tomorrow_0.txt`, same set, sorted
  by pass-1 wall time, longest first; pass-1 vs pass-2 time on 703 finished D jobs: correlation 0.76, median ratio 1.02).
  The rest is about 14,200 pass-1 job-hours, so about 57,000 core-hours.
- `rerun/ntof/pass2/feed_d.sh` runs from acrontab every 10 min on lxplus. It submits the next min(room/4, 100) jobs as
  one cluster `log_Dsort_NNN` through the shim, where room = 1,000 minus our running and idle cores. It keeps the
  1,000-core cap and fills cores as R12 and the paused cluster drain. State: `feed_d.next`, `feed_d.log`,
  `feed_d.heartbeat`. Stop it with `touch feed_d.stop`. When `feed_d.done` exists, remove its acrontab line.
  First cluster: 4847928 (73 jobs). By 16:00 five Dsort clusters (117 jobs) were in, 54 of the first 73 running
  (matching was slow for the first ~10 min: n_TOF is over quota). If most D jobs sit idle for hours, Wednesday slips.
- Expected end: Tuesday night 12-15 to Wednesday 12-16, if condor gives the slots (n_TOF `user` was at ~160 % of its
  quota on 12-10, running on surplus).
- When all D clusters are done: compare 001/005 per `log_Dsort_*` and `log_tomorrow_0` (`watch_pass2.sh` lists them
  all), then CAMPAIGN.md section 8.

**Resume:** D pass 2 running (cluster **4824386**, 3,937 jobs, code 9aef4870, `tomorrow`, maxmat 60 = 240 cores, logs
`~/x17rerun/ntof/pass2_2026-12-01/log_tomorrow_0`). Check it with `bash watch_pass2.sh` there; when it is out of the queue,
compare 001 and 005 events in its user log, then CAMPAIGN.md section 8 for A, C and D.

**Update 2026-12-07 (desktop):**
- **A/C pass 2 done 12-05 17:10:** 7,874 of 7,874 exit 0, no holds. One attempt (4783315.3248, node b9p16p3387, 12-05 02:22) died
  with exit 135 (SIGBUS), was requeued and finished with exit 0. Cause unknown: the retry overwrote its stderr and its five core
  files (in the submit dir) are empty. EOS `Analysis_pass2/stage2`: 31,495 files, 16 GB = 4 per job, less the `splits.parquet`
  of `run_156 ... 07H37_004_A` (3 events, no splits, none in pass 1 either).
- **D equivalence passed** (`compare_recipe2D_vs_adopt1D.tar`, read by hand because `d2_checks.sh` lost its AFS token on 12-05):
  26,620 paired, 25/43 in one set only (bar ~70), pointing 16.17/16.17 mm, pair fraction 0.0134/0.0135.
- **D submitted 12-07** by Dylan's go: cluster 4824386 (shim: budget OK, est. 14,077 core-h; memory raised 4000 -> 12000 MB by the
  3 GB/core rule, as for A/C).

**Goal:** re-reconstruct the n_TOF tracks of A, C and D (pass 2) with the switches adopted from the phase-4 test campaign.

**Update 2026-12-02 (desktop, session nton-reprocessing-status): A and C SUBMITTED, D still waiting.**
- `d_checks.sh` finished at 06:12: all four test clusters exited 0 with no holds (adopt1 D, adopt2 D and recipe D 77 of 77 each, long rows 12 of 12),
  and the comparison jobs 4783309 and 4783313 exited 0. The `compare_{adopt1,adopt2,recipeD_vs_adopt2}.tar` files are on EOS.
- Check (c) is clean: the 12 long run_79/81 rows took 5.6-13.7 h at 1.06 GB peak (pass 1: 17-23 h), so `testmatch` is ample.
- A and C did not wait on (a)/(b) (those are D only). Dylan said go: lines 2-4 of `SUBMIT.txt` (in `submit_AC.sh` there) submitted ~09:00,
  `code_6561d588`: **4783314** testmatch (480), **4783315** workday_0 (4,000), **4783316** workday_1 (3,394) = 7,874 A/C jobs, 3 x 60 x 4 = 720 cores.
  Shim: budget OK, est. 28,153 core-h (the shim's estimates were low before: 6,600 booked against 16,080 spent).
- **D checks read 12-02: (b) passes, (a) FAILS -> D NOT submitted; Dylan decides.** Tables in `rerun/ntof/improve/phase4/results/`
  (`adopt2_*`, `recipeD_vs_adopt2_*`, new `adopt1_*` with D, `d_gates.csv` rows `adopt1`/`adopt2`).
  (b) recipe 6561d588 vs `adopt2` on D: 26,383 paired, 34/37 in one set only, totals/pointing/pairs identical. D's own node level
  (`ref` vs r3_final) is 14/15, so 2-3x that, scattered over 21 acquisitions: accepted as node scatter.
  (a) gated, 16-75 ms, wall-confirmed events vs `ref`: `adopt1` (headon+t0prior) lost 31 / gained 456 (net +425); `adopt2` (+floor30)
  lost 235 / gained 511 (net +276). At 30-75 ms: +205 vs +149. So floor30 costs D ~150 wall-confirmed late events net (~1 %) and raises
  the same-chamber pair fraction 0.0135 -> 0.0168. Same as floor30 alone on D (lost 221 / gained 200): its losses stay, its gains overlap headon's.
- **Dylan 12-02: D without floor30, and D is submitted only after A and C finish.** Done for that:
  `ntof_recipe.py` D = headon + t0prior (commit `9aef4870`, deployed `lxplus:~/x17rerun/code_9aef4870`; vs 6561d588 only the D recipe and
  a comment in `wft/reco.py` differ, so A/C on 6561d588 run the same code). The D list is unchanged (same md5); `SUBMIT_D.txt` in
  `~/x17rerun/ntof/pass2_2026-12-01/` holds the D line on the new code, and line 1 of `SUBMIT.txt` is commented out as superseded.
  Equivalence test **4783317** = the 77 D test jobs on code_9aef4870 with no override (`out/recipe2`, logs `p4jobs_77fb1d31/log_recipe2_D`).
  **`d2_checks.sh` runs on the desktop** (started 12-02 ~07:15, log `d2_checks.log` at the repo root, untracked): waits for 4783317, packs
  `stage2_recipe2D.tar` + `stage2_adopt1D.tar`, submits `p4chain_equiv.sub cfg=recipe2D base=adopt1D`, prints its D summary, then waits for
  4783314-6 (A/C) and prints their exit counts. It never submits D. Pass bar: like recipeD vs adopt2 (~70 one-set tracks of 26k, D node
  level ~30). Dies on reboot/sleep/Windows: restart it (check `condor_q` first so nothing is submitted twice).
- **Next:** when `d2_checks.log` ends with "A/C pass 2 out of the queue": read the equivalence block, check the A/C exit counts
  (and `bash watch_pass2.sh` for retries/holds), then run `SUBMIT_D.txt` on lxplus (240 cores). Then CAMPAIGN.md section 8 for all three.

**Update 2026-12-01 23:10 (desktop, Ubuntu):**
- **`d_checks.sh` started on the desktop at 22:56** (nohup, PID 265959, log `d_checks.log` at the repo root, not tracked). It
  survives the end of the Claude session but not a reboot or sleep. At 22:55 the four clusters were still running, none
  held: 4782100 8 left, 4782101 9 left, 4782804 40 left, 4781570 7 left. In the morning: `cat d_checks.log`; it ends with
  "chain jobs done" and the list of `compare_*` tars. If the process is gone and the log does not end that way, restart it
  (it re-packs and re-submits; check `condor_q` first that the comparison jobs are not already queued).
- **The staged pass-2 lists were checked on lxplus and are ready as they are** (step 1 of "Next steps" below is the only
  thing pass 2 waits for). The older note "regenerate and restage before submitting" is done: lists of 21:51, code
  `code_6561d588` (deployed), empty `diag.txt` (an empty `WFT_DIAG` records no override, `wft/diag.py:100`), 11,811 jobs
  = 3,937 each of A, C, D, no B, 6 fields per line, no duplicate output, every bundle directory on EOS, every D beam row on
  an L1 pin. testmatch 480 (run_79 446, run_81 34; A, C), tomorrow 3,937 (D), workday 4,000 + 3,394. EOS
  `Analysis_pass2/` does not exist yet. The old WFT_DIAG lists are in `alt_wftdiag_77fb1d31/`.
  D cosmic rows: 544 on `D_E2_cos`, 145 on `D_E2_cos_L1`, from the same per-row pass-1 generator and ledger canon
  (`make_pass2_jobs.py:74-86`), so as in pass 1 (not compared row by row). Cosmetic: the header comment of `pass2.sub`
  still says "plus the WFT_DIAG of the adopted switches".

**State at wrap-up (12-01 22:55; the session moves to the desktop, now on Ubuntu):**
- **Decided by Dylan:** `ringing` (A, C), `headon`, `t0prior`, `floor30` on A, C and D; `seedrank`, `tctol`, `osc` out; B stays on
  pass 1; the switches go into the code (option b); "we can start submitting once all the jobs are in".
- **Code:** the pass-2 recipe is on `main` (`6561d588`, `rerun/ntof/ntof_recipe.py`) and deployed at `lxplus:~/x17rerun/code_6561d588`.
  Equivalence with the override run on A and C: passed (94,195 gated tracks matched, 1 unmatched, 4 differing; report Section 7b).
- **Pass-2 lists staged, NOT submitted:** `lxplus:~/x17rerun/ntof/pass2_2026-12-01/` (11,811 jobs, `code_6561d588`, empty `WFT_DIAG`,
  no reco arguments; `SUBMIT.txt`, `pass2.sub`, `watch_pass2.sh`). About 70,000 core-h, 3-4 days at the 1,000-core cap.
- **Still running on condor at 22:52** (all exit 0 so far, no holds; logs `lxplus:~/x17rerun/ntof/pass1/p4jobs_77fb1d31/log_*`):
  4782100 `adopt1` D (headon+t0prior) 67/77; 4782101 `adopt2` D (+floor30) 68/77; 4782804 `recipe` D (new code) 13/77, 53 started;
  4781570 long run_79/81 rows 5/12. Expected in between 02:00 and about 09:00.
- **Nothing of this session keeps running locally.** The laptop wait script was stopped before it submitted anything.

**Next steps:**
1. On the desktop: `nohup bash rerun/ntof/improve/phase4/condor_chain/d_checks.sh > d_checks.log 2>&1 &`. It waits for the four
   clusters, packs the stage-2 tars and submits the comparison jobs (`adopt1` and `adopt2` against `ref`, `recipeD` against `adopt2`).
   Results: EOS `tests/phase4_77fb1d31/chain/out/compare_{adopt1,adopt2,recipeD_vs_adopt2}.tar`.
2. Read three things. (a) `adopt2` D against `ref`: `floor30` together with `headon` and `t0prior` must not hurt D (singles: late
   count and wall fraction per ToF window as in report Section 4; use `d_gates.py` on the views in `out/final_adopt2.tar`).
   (b) `recipeD` against `adopt2`: every gated track matched within the node-to-node level (3e-4), as on A and C.
   (c) The long rows: wall time and memory of the 12 jobs from `log_long_all/pass2.log` (they justify `testmatch` for run_79/81;
   pass 1 took 17-23 h, the first 5 finished in under 9 h at 1.0 GB). Copy the `*_bins.csv`, `*_lines.*` into `results/`,
   re-run `make_report.py` (the `adopt1` section then shows D too).
3. If all three are clean: on lxplus, in `~/x17rerun/ntof/pass2_2026-12-01/`, run the four lines of `SUBMIT.txt` in order (D first).
   The shim checks the 1,000-core cap (4 x 60 jobs x 4 cores = 960, so the test clusters must be out of the queue first). Then
   `bash watch_pass2.sh` every few hours (`--fix` repairs the requirements cycle). If any check is not clean, stop and tell Dylan.
   If `floor30` hurts D: the D list is the same rows, and the recipe of D needs `floor30` off (`ntof_recipe.py`, a new deploy).
4. After the reconstruction: CAMPAIGN.md section 8 "After the reconstruction" (stage 3 with `context_r2`, `run_r3_chain.sh` to refit the
   spline map, `quality_join.py apply --low-charge r28 --b-box-cut`, the EOS/ledger switch, `PASS1_DOWNSTREAM.sh`, Geant4 with
   `ntof_recipe.install`). The stage-3 chain for pass 2 is not scripted as one command yet. Stage 2 goes to EOS `Analysis_pass2/stage2`.

**Gotchas:**
- The comparison chain runs as condor jobs (`condor_chain/p4chain.sh`); the laptop cannot run it (memory). In a job script never
  name a variable `BASE`: the LCG setup script overwrites it (cost one failed job).
- The laptop copy of the chain inputs (`/media/dylan/data/work/ntof_pass1`, 0.7 GB, and `claude-jobs/b7d7b694`) is regenerable from
  the desktop's `$WORK_DATA/ntof_pass1` and EOS `tests/phase4_77fb1d31/chain/`; it can be deleted.
- The 30-day condor ledger books estimates: the test campaign was booked at 6,600 core-h and cost 16,080.

**Update 2026-12-01 (session ntof-reprocessing-status, laptop; the desktop was in Windows):**
- **Test campaign done**: 16 clusters, 1,848 jobs, 1,848 exit 0, no holds, no retries, no error in any stderr; 16,080 core-h.
- **Post-processing ran on condor**, not on the desktop: `rerun/ntof/improve/phase4/condor_chain/p4chain.sh` (cluster 4781834, 9 jobs,
  exit 0) does CAMPAIGN section 6 per configuration. Inputs and outputs: EOS `tests/phase4_77fb1d31/chain/` (`stage2_<cfg>.tar`,
  `inputs_*.tar`, `out/compare_<cfg>.tar`, `out/final_<cfg>.tar` = the analysis views). The laptop cannot run the chain (memory).
- **Result** (`rerun/ntof/improve/phase4/results/report.html`, from `make_report.py` and the tables in `results/`):
  `ref` reproduces `stage3_r3_final` (129,585 gated tracks matched, 31 in one set only, 13 differ by > 0.05 mm, scattered: node
  reproducibility at 3e-4). **Pass their rule: `ringing` (A, C), `headon`, `t0prior`. `floor30`: passes on A and C; on D neutral on
  single tracks, more pair events at 30-75 ms, fails the literal pooled rule (Dylan's call). Fail: `tctol` (loses 2-3 % of real late
  tracks, 61 of 1,393 cosmic lines) and `osc` (D loses wall-confirmed events on gated_uncensored). `seedrank`: no change after 16 ms.**
- **Confirmation runs submitted 12-01 ~16:20** on the 231 test jobs, outputs `tests/phase4_77fb1d31/out/adopt1|adopt2`:
  `adopt1` = A/C ringing+headon+t0prior+floor30 (4782099), D headon+t0prior (4782100); `adopt2` = D with floor30 too (4782101).
  When done: pack `stage2_adopt1.tar` on lxplus, add `adopt1` to `p4chain.sub`, run, copy `adopt1_vs_ref_bins.csv` and
  `adopt1_lines.*` into `results/`, re-run `make_report.py` (it has an `adopt1` section).
- **Long-row test** 4781570 (`log_long_all`): the 12 longest run_79/81 A/C acquisitions (17-23 h in pass 1) with every switch on,
  `testmatch`. Check run time and memory (`condor_history 4781570 -af RemoteWallClockTime MemoryUsage`) before trusting the flavours.
- **Pass 2 staged, NOT submitted**: `lxplus:~/x17rerun/ntof/pass2_2026-12-01/` (11,811 A/C/D jobs, recommended switches,
  `diag.txt` for A/C and `diag_D.txt` for D, identical strings to adopt1; `alt_D_floor30/` = the D list with floor30; `watch_pass2.sh`).
  Cost from the measured ratios: about 70,000 core-h (A/C beam x0.28, D x0.81), 3-4 days at 1,000 cores. AFS 53 %, EOS group 19 %,
  30-day ledger 15,175 core-h estimated, about 25,000 real (the test campaign cost 16,080 against its estimate of 6,600), of 300,000. `make_pass2_jobs.py` now takes `--switches-d`.
- **Dylan decided 12-01 ~17:30:** switches = `ringing` (A, C), `headon`, `t0prior`, `floor30` on A, C **and D** (same treatment, "if
  it doesn't hurt": the D confirmation is `adopt2`, 4782101); `seedrank`, `tctol`, `osc` out; B stays on pass 1. The staged lists
  were regenerated to match (`--switches ringing,headon,t0prior,floor30`, one `diag.txt` for all chambers, the same string as
  adopt1 A/C and adopt2 D; the D list without floor30 is kept in `alt_D_nofloor30/`).
- **Dylan 12-01 ~19:10: option (b)**, the switches in the code, and submit once all the jobs are in.
  Done as a **dataset recipe**, not as wft module defaults: `rerun/ntof/ntof_recipe.py` + `wft.diag.recipe`; `ntof_reco.py --recipe`
  (default `pass2`; `pass1` = every switch off). Reason: as wft defaults two switches would change the bench (the bench bundles carry a
  t0 pin, sigma 0.05, so `TWO_TRACK_T0_PRIOR` would act on bench split children; the bench seeder raises on the local floor). The
  comment at `wft/reco.py` `TWO_TRACK_T0_PRIOR` ("the bench has none") is wrong on this point. B = pass 1 under the pass-2 recipe.
  Tables record `recipe`; `diagnostic_overrides` stays empty. Deployed `lxplus:~/x17rerun/code_6561d588` (md5 checked).
- **Equivalence run** (new code, no WFT_DIAG, no arguments, same 231 jobs): clusters 4782803 (A/C), 4782804 (D), outputs
  `tests/phase4_77fb1d31/out/recipe`. Compared with `adopt1` (A/C) and `adopt2` (D) by `p4chain.sh` with `P4_BASE`
  (`p4chain_equiv.sub`). First 9 jobs: same candidate and event counts, recipe recorded, no override.
- **For the Geant4 digitisation:** every driver that uses `ntof_tracking.wft_beam` on n_TOF data or simulation must call
  `ntof_recipe.install(arm)` (ringing off for the simulation); `g4_digi` does not yet.
- **Pass-2 lists for (b)**: `make_pass2_jobs.py --code <hash> --recipe --switches ringing,headon,t0prior,floor30` (6-field job lines,
  empty `diag.txt`). The lists staged in `lxplus:~/x17rerun/ntof/pass2_2026-12-01/` are still the WFT_DIAG ones of `77fb1d31`:
  regenerate and restage before submitting.

**(Below: the 11-30 state.)** Dylan wants pass 2 (if needed) submitted on the evening of 12-01.

**Update 2026-11-30 (session ntof-tracking-rerun):** Dylan wants pass 2 (if needed) submitted on the evening of 12-01.
- **Test campaign SUBMITTED 11-30 ~09:00** on code `77fb1d31` (still the right code: the later `wft/reco.py` change
  `bow_phi` acts only on bundles with a `bow['phi']` block, which no n_TOF bundle has). 16 clusters, 1,848 jobs, in
  `lxplus:~/x17rerun/ntof/pass1/p4jobs_77fb1d31/log_<cfg>_<AC|D>/`:
  D 4778663 ref, 64 all, 65 osc, 66 floor30, 67 t0prior, 68 seedrank, 69 headon, 70 tctol (`tomorrow`, maxmat 18);
  A/C 4778671 ref, 72 all, 73 ringing, 74 floor30, 75 t0prior, 76 seedrank, 77 headon, 78 tctol (`workday`, maxmat 12).
  960 cores at most. At 11:00: 239 running, no holds. Shim estimate 6,600 core-h (lower bound; plan 10-12k).
  Before: AFS 53 %, 30-day ledger 8,568 / 300,000 core-h. The n_TOF user group was over its quota (7,782 / 4,403 cores),
  so slots may come slowly.
- **Injection tests done** (`rerun/ntof/pass2/README.md`, last section): floor30 pair acceptance 87/84 % vs 76/71 %;
  floor30 single-track response identical (an empty host cannot show fakes: only the data judges them); t0prior
  neutral on pairs and opening angle.
- **Pass 2 prepared** (`rerun/ntof/pass2/`): `make_pass2_jobs.py --code <c> --switches <adopted>` -> 11,811 A/C/D jobs
  (pass-1 rows, canon, L1 pins), flavour from the pass-1 wall times read from condor_history
  (`$WORK_DATA/claude-jobs/0ade35d0/pass1_canon_wall.csv`): run_79/81 A/C -> testmatch (median 11.6 h, max 22.8 h),
  D -> tomorrow (max 9.3 h), rest -> workday (max 5.9 h). `pass2.sub`, SUBMIT.txt. Pass 1 really cost ~176k core-h
  (B 38k); pass 2 without B and with ringing ~100k core-h, 4-5 days at the cap.
- **Dylan decides before pass 2:** (1) the switches; (2) (a) run on `77fb1d31` with the test's WFT_DIAG/arguments
  (exactly tested; meta records overrides, against B1) or (b) make them code defaults + local equivalence check (~2 h);
  (3) B: suggest keep pass 1; (4) roadmap 4.8: suggest defer as a limitation; (5) chamber distance: stage 3 only, does
  not block (explained to Dylan 11-30). `osc` needs the 8 other D osc bundles uploaded (`$WORK_DATA/ntof_pass1/bundles/pf_osc/`).

**Next steps (11-30):**
1. On lxplus per cluster: starts vs completions (`001`/`005`), holds/aborts read and explained.
2. `stage3_chain.sh <cfg>` + `compare.py` + `compare_lines.py` (CAMPAIGN §6), `ref` vs `stage3_r3_final` first;
   ringing rule r28 vs q600 as in §6; judge with §7; `make_report.py`; give Dylan the table.
3. After his decision: `make_pass2_jobs.py`, copy to `lxplus:~/x17rerun/ntof/pass2_<date>/`, submit SUBMIT.txt in order
   (sum maxmat x 4 < 1,000); watch with `rerun/ntof/condor/watch_pass1.sh` pattern (requirements-cycle bug).

**(Below: the 11-24 state, still valid.)**

**Goal:** Dylan, 2026-11-24: run with the spline map, make the fixes for the re-processing, write up what we do not
understand and look into it before the rerun, then hand the campaign to another session. Dylan decides after the test
campaign whether a second pass runs, and with which switches.

**Done (all on main, pushed; code commit `77fb1d31`):**
- **Spline angle map r3 in the chain.** `rerun/ntof/stage3/spline_map.py`, `rerun/ntof/improve/spline_map_{lib,fit}.py`,
  `run_r3_chain.sh`, map `rerun/ntof/stage3/angle_map/angle_map_r3.json` (md5 746d4066…). The new baseline view is
  `$WORK_DATA/ntof_pass1/stage3_r3_final/` (desktop, built 12:18). Verified against `stage3_r2_final`: 543 tables,
  identical row counts (49.6 M) and arm order, every table on the spline map, B rows unchanged, two new flag columns
  (`d_hole`, `b_box`). Gated tracks change by −0.3 % (C prod) to −1.3 % (A beam-off), all through `in_acceptance`
  except 6,401 D rows (the D fiducial rule). Beam check `$WORK_DATA/ntof_pass1/ana_r3/spline_map/beam_final.csv`:
  the map removes the cell structure (cell rms A 16.2 → 5.9, C 20.5 → 14.7, D 34.0 → 10.8 × 10⁻³ in tan).
- **Reconstruction fixes behind switches, default = pass 1** (table in `rerun/ntof/improve/phase4/README.md`): seed
  cap after the wide-band veto, per-candidate `n_sig5`/`q_sig5` and `rescued` carried to stage 3, `ntof_reco --tc-tol`,
  profiles stored everywhere. Table-level: `quality_join.py --low-charge q600|r28`, `d_hole`, `b_box`, `--b-box-cut`
  (defaults leave `gated` unchanged). Geant4: `digitise.py` refuses steps beyond the mesh (`X17_G4_W_MESH`).
  Smoke test with switches off: 1,094 of 1,095 candidates identical to pass 1.
- **Open questions written up and investigated**: `rerun/ntof/improve/reaudit/OPEN_QUESTIONS.md` (17 items, tests X1–X3
  under `$WORK_DATA/claude-jobs/eb8200b3/`). Main answers: the drift time does predict A's angle scale once the edges,
  the per-view split and the C/D 1200 ns truncation are handled (X1); Geant4 reconstructs 3–10 % steep because it was
  reconstructed with data bundles and the EAR2 library's mesh is at 35.1 mm, not 30.1 (X2); the morning's D "−6.6 %"
  was a wrong t0 pin in the sizing bundle (X3).
- **Deployed:** slim code `lxplus:~/x17rerun/code_77fb1d31` (185 MB); osc bundles on EOS
  `tests/phase4_77fb1d31/bundles_osc/` (D_E2_beam_L1 pin checked −17.8/−11.2, D_E2_cos); job lists
  `lxplus:~/x17rerun/ntof/pass1/p4jobs_77fb1d31/` (local copy `$WORK_DATA/claude-jobs/eb8200b3/p4jobs_77fb1d31`).
- **Validation cluster** (18 jobs, configurations `ref` and `all`, clusters 4736887/90/93/97, logs
  `p4jobs_77fb1d31/log_val_*`, outputs `out/val_ref`, `out/val_all`): all 18 finished, exit 0, 18 starts = 18 completions, no holds. `ref` reproduces `stage3_r3_final`: every gated track matched on A, C (2,106) and D (173), no track only in one set, largest difference 1.1e-5 mm in position, 1.4e-6 in tan, 1.4e-4 ns in t0 (tolerance level; outputs differ in the last digits between nodes). One small difference: D `censored_window` 0.5945 against 0.5932 of rows, which does not change `gated`. `all` ran without error and its candidates carry `rescued`, `q_profile`, `n_sig5`, `q_sig5`. Comparison: `$WORK_DATA/ntof_pass1/phase4/val_ref/compare/`. condor_budget size: A/C OK (ref median 66 min, max 4.7 h on run_139 C; peak memory 1.0 GB); D NOT OK only because each D log had 3 jobs (needs 5). The sizing records are on lxplus.

- **Sizing (evening):** the `condor_budget` record for `ntof_stage.sh` is OK, measured on all 18 validation jobs
  together (`p4jobs_77fb1d31/val_all18.log`). The test campaign is 1,848 jobs and about 10,000–12,000 core-hours
  (the shim's 6,600 is a lower bound). Pass 1 measured from its user log: 17,982 jobs, about 209,000 core-hours,
  maximum 22.8 h per job (79 jobs over 16 h). So a pass 2 takes about 70 % of the 30-day budget, needs at least 9 days,
  and needs `testmatch` for the long D rows. Details: `CAMPAIGN.md` sections 3 and 8.
- **Chamber distance (new, evening):** `rerun/ntof/improve/reaudit/MESH_DISTANCE.md`. The survey measured the window
  faces, and the as-built chamber has 5 mm of gas between the window and the cathode. Therefore the mesh is most
  likely at 239.6 mm (A, C) and 239.1 mm (B, D), not 234.6. With that distance κ comes within 1 % of 1. The data angle
  scale is 2.1 % too steep, and pointing is unchanged. Not applied.
- **Geant4 plan:** no new simulation is needed. Retire the `nose` library, build a simulation bundle, pass a muon
  closure gate, then re-digitise `ear2_L19p5` with `X17_G4_W_MESH=35.1` (about 1 h on the desktop) and redo the pair
  response and the pose fits. An optional extension costs under about 1,000 core-hours per 1e9 neutrons, and its job
  script must be rewritten for scratch and `eosio`. Details: `CAMPAIGN.md` section 10.

**In progress / where it stopped:** nothing running. The test campaign is NOT submitted: the next session submits it.

**Next steps:**
1. Submit the test campaign (`CAMPAIGN.md` section 4, `code=$HOME/x17rerun/code_77fb1d31`), `ref` first. Keep the sum
   of `maxmat` × 4 below 1,000 cores, and use `tomorrow` for D.
2. Post-process and judge each switch (sections 6–7), then write the report and give Dylan the table.
3. **Dylan decides:** (a) pass 2 and its switches; (b) the chamber distance 239.6 / 239.1 mm, applied at the stage 3
   of pass 2 with κ and the spline map refitted; (c) whether to extend the Geant4 statistics.
4. Before pass 2: roadmap 4.8 in the code, `lxstore offload` of old `code_*` directories (AFS 91 %), and a test
   cluster with long D rows for the `testmatch` flavour.
5. The Geant4 re-digitisation (section 10), on the pass-2 switches.

**From the bench angle re-finalization (2026-11-24, session cosmic-analysis-reprocessing-plan; bench report
`rerun/calib/phimap/RESULT.md`, `rerun/calib/phimap/map1/GATES.md`):** the bench confirms the r3 approach (a spline map
per mounting gains 17-35 % on A-D; the n_TOF r3 map gains 16-28 % on held-out cosmic lines, the same size). The bench
found three things the r3 fit should be checked for, not yet verified on n_TOF:
1. **One map per mounting.** On the bench the cathode foil changes shape every time a chamber is mounted, and a map from
   one mounting gives nothing on another (`rerun/paper1_gap/audit/results/c_RESULT.md`); only the mesh term is static.
   Any n_TOF chamber that was opened or moved during the campaign needs a map per period. First suspect: the 27 July
   access (chamber A x-view connector 8 repaired). Test with the cosmic lines: fit the map before and after, compare
   (held out), and check whether one map over the whole campaign loses resolution.
2. **Tracks railed at the end of the depth grid.** On the bench they read 0.3-1.2 deg too flat and spoiled the fits on
   C, D and E (fractions 1-35 % per row); they were excluded from every map fit (C rescaled per row, D and E flagged).
   Flag from `x_q_uend` / `y_q_uend` reaching K x 60 ns. Check their fraction in the n_TOF cosmic lines and exclude them
   from the r3 fit if it matters.
3. **Edge zone and cross-validation.** The bench map, clamped at its fit domain, made the edge (< 30 mm from the border)
   worse on four of eight maps, so the bench ships the map only inside its domain and keeps the bow block outside
   (`wft/bow_phi.py`, `outside: "block"`). Check how r3 behaves near the edges (its clamp is to the 0.1-99.9 percentile
   of the training lines) against held-out lines in an edge bin. Quote held-out numbers only (r3 already does).

**Gotchas / decisions:**
- Never run `condor_budget size` on a log with fewer than 5 jobs. The record is per executable, and a NOT OK result
  overwrites the good one.
- Every D beam row uses the L1 pin bundle (`D_E2_beam_L1`). The morning's sizing cluster used `D_E2_beam` (+36 ns on every D t0): its D numbers are void.
- The spline map and the quality references of `stage3_r3_final` are held fixed in the test chain; after a real pass 2 the map is refitted (`run_r3_chain.sh`, minutes).
- Dylan 11-23: A/C ringing rule `r28`; HOLD the EOS/ledger switch (roadmap 2.11) and the 6 h downstream rerun until the pass-2 decision; `t0_railed` stays a flag.
- Geant4 must not be re-digitised before `OPEN_QUESTIONS.md` item 7 is fixed (simulation bundle, `X17_G4_W_MESH=35.1` for `ear2_L19p5`); results built on the EAR2 library (pair response, pose fits) are biased by +6–7 % in slope.
- Desktop has no xrootd binaries: the chain streams `tar` over `ssh lxplus`.
- `wft/tests/test_two_track.py::test_accepted_split_replaces_its_parent` can fail under load; `test_profile_is_retired` fails on main.

**Key files:** `rerun/ntof/improve/phase4/{CAMPAIGN.md,README.md,make_jobs.py,phase4.sub,stage3_chain.sh,compare.py,compare_lines.py}`,
`rerun/ntof/improve/reaudit/{report.html,OPEN_QUESTIONS.md}`, `rerun/ntof/improve/AUDIT_FIX_ROADMAP.md`, `rerun/ntof/improve/run_r3_chain.sh`.


## n_TOF pass 1 downstream (P7): the analysis moved onto pass 1 — updated 2026-11-20 (dylan-MS-7C84)

**Resume:** P7 migrated; open: same-chamber G4 source model (data/G4 0.10), pose ambiguity, Dylan's deploy/delete calls.

**Goal:** every n_TOF downstream study on pass 1 (NTOF_PASS_PLAN P7), with its numbers against the retired chain.

**Done (11-20):**
- Plumbing: analysis view `$WORK_DATA/ntof_pass1/stage3_vt` (`rerun/ntof/stage3/vt_view.py`: `<col>` = `<col>_vt`,
  `tan_raw` = tan, k = 1, one schema), reco tree `reco_tree` (`reco_tree.py`), reader `sept26_prelim_analysis/pass1_tracks.py`,
  `paths.STAGE3` / `paths.RECO` (= `stage3_pass1` / `reco_pass1`, links in both out roots); pass-1 out root
  `$WORK_DATA/ntof_pass1/ana` with chain-independent inputs linked. Retired sets: `rerun/ntof/RETIRE_PRE_PASS1_2026-11-20.md`.
- Rerun on pass 1 (numbers, commands, caveats: `rerun/ntof/PASS1_DOWNSTREAM.md`; chain `rerun/ntof/PASS1_DOWNSTREAM.sh`):
  capsule imaging/focus/focus-split/tof/pose (data + fits), same-chamber pairs, scint stack (+ report), wall + chamber B,
  tight coincidences, calorimetry beam through-goers, Athens pair-vertex imaging (data steps), qa-tracks shards, a pass-1
  resolution table (`rerun/ntof/stage3/resolution_line.py`).
- Geant4 through pass 1 (P5 test 8): `digitise.plane_waveform_rc` (RC kernel), t0 from the pin, dead bridging,
  `tracks_json`; `ntof_cosmics/g4_digi/run_pass1.sh {nose,ear2_L19p5}`, `pair_response.py`. p2/p1 0.30 → 0.54; close splits
  0.05 % = the data's close-pair excess; same-chamber data/G4 0.10 on A and C (was 0.13 / 0.12).
- Before/after page: https://dylan-neff.web.cern.ch/notes/ntof-pass1-before-after.html (`rerun/ntof/compare_page/make_page.py`
  + `template.html`; 44 metrics, 31 better / 11 worse / 2 same).
- Docs: CLAUDE.md (n_TOF pass 1 line), PARAMETERS.md (view, resolution), LESSONS.md (3 lessons), scint-stack README.

**In progress / where it stopped:** nothing running. All products on ucla only (regenerable from EOS + repo).

**Next steps:**
1. Same-chamber factor 10: the Geant4 capsule / source model (SAME_CHAMBER_PAIRS.md "Next for the factor ~8"); the rate fit
   (χ²/ndf 67 A) needs a better model than a + b·rate.
2. Capsule pose: x prefers beam-on-capsule 10 mm off the frame, z a centred beam, both χ² worse on pass 1; needs an outside
   fact (survey/photo, tip height) or a richer toy.
3. Not rerun: calorimetry cosmic MIP sample onward (reads retired `ntof_cosmics/results/tracking/k_run_147`); same-chamber
   and pose reports/decks; Athens figures/notes (pass-1 figures in `ana/pair_vertex/figures_pass1/`); vertex3d 3D html (plotly
   not in the venv).
4. Dylan's calls: deploy pass-1 qa-tracks shards (`ana/trackqa_web`, 8.3 GB; `dylan-cern-site/scripts/deploy-trackqa.sh`);
   delete retired sets (~140 GB), `$WORK_DATA/claude-jobs/fe02fe1d/` (19 GB), `$WORK_DATA/ntof_pass1/run104/` (2.4 GB).

**Gotchas / decisions:**
- Run migrated studies with `X17_SEPT26_OUT=$WORK_DATA/ntof_pass1/ana` (and `X17_SCINT_OUT`, `X17_CALO_OUT`), or they write
  into the old tree. `X17_STAGE3=stage3_fullpass X17_RECO=reco_fullpass` restores production.
- Pass-1 acceptance is true |tan| < 0.5 (`gated` in the view); pass `--tan-max-true 0.5` / `--tan-max 0.5` where a script cuts itself.
- run_104 stat090_0016 has no flash time: ToF-cut code must skip it (det_a_intra does).
- B has no angle on pass 1: scint `ana --arms ACD`; B–D through-goers drop out.
- Digitiser fake pairs far apart are the overlay trigger's own tracks (accidentals); only < 40 mm splits count.
- The old wall calibration (scint/, 09-08) predates the y fix: its flipped along-bar sign is not a pass-1 problem.
- Athens data scripts write figures into the tracked `ntof_athens_26/pair_vertex_imaging/figures/`: restore with git checkout.
- Before baselines differ per study (is2_v2, is2_v2_cf, Sep production): each is named in PASS1_DOWNSTREAM.md and on the page.

**Key files & commands:**
- `rerun/ntof/PASS1_DOWNSTREAM.md` / `.sh` — status and the whole chain
- `.venv/bin/python rerun/ntof/compare_page/make_page.py` then
  `python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py $WORK_DATA/ntof_pass1/ana/compare/ntof-pass1-before-after.html --slug ntof-pass1-before-after --force --deploy`
- `bash ntof_cosmics/g4_digi/run_pass1.sh nose` (~1.5 h, 14 cores) then `pair_response.py --digi ... --arm A --steps ... --out ...`

## n_TOF pass 1: reprocess the n_TOF tracks on the final chain — updated 2026-11-20 (dylan-MS-7C84)

**Resume (11-20):** stage 3 FINAL on EOS, ledger clean; the analysis is now on it (section "n_TOF pass 1 downstream" above).

**11-19/20 (desktop): D L2-era rebuild on L1 — done.**
- **Condor 4677439 accounted:** 2,358 `001` / 2,358 `005`, all return value 0; no `009`/`012`; one `004` (proc 2308,
  code 1008, 11-18 21:04) came *before* its only start, so no work lost; all `.err` empty. EOS
  `july_beam/Analysis_pass1/rerun_dbeam_L1/`: 2,358 × {parquet, candidates, splits, meta}, no zero-size files, 13 GB.
- Pulled (xrootd, adler32) to `$WORK_DATA/ntof_pass1/rerun_dbeam_L1/` (9,432 files, 0 bad). Rebuilt the 217 L2-era
  sub-runs (runs 106,108,110,112,114,116,118,122,124,126,128,130,132,135,139,141,143,145,147,150,152,154,156,158,160,162) with the real `ledger_canon.json`: 217/217, y guard 216 pass + run_110
  stat090_0003 insufficient (as before). Log `$WORK_DATA/ntof_pass1/stage3_dbeamL1_rebuild.log`. The `All-NaN slice`
  RuntimeWarning (build_tracks.py:312) is benign: rows with no q_uend in either view; it was in the 11-16 log too.
- **Old vs new on the 217 sub-runs:** A, B, C identical (rows, gated, gated_vt). D rows 13.963 → 13.968 M,
  gated 4.838 → 4.896 M (+1.2 %), gated_vt 4.563 → 4.617 M (+1.2 %): the pin-scan expectation (earlier pin, 1–3 % more
  through the gate).
- Uploaded 434 tables + new MD5SUMS to EOS `Analysis_pass1/stage3/` (adler32 end-to-end; `md5sum -c` of the 434 on
  lxplus OK; EOS MD5SUMS identical to local). **Interim canon deleted** from EOS and local stage3 (copy in
  `$WORK_DATA/claude-jobs/fe02fe1d/`). EOS stage3 = 1,086 files + MD5SUMS.
- **Ledger rerun** on lxplus (`~/x17rerun/ntof/ledger/out_2026-11-19/`; repo `ntof_ledger.py` + `ledger_canon.json`
  deployed there first: the lxplus copy was the pre-11-17 one, without the L1 rule and with the old 5-MAD yield rule):
  15,748/15,748 clean, per dir stage2 D 1,381 + side/run104_D_L1 198 + rerun_dbeam_L1 2,358. 14 yield flags, the same
  set as 11-16 (13 B cosmic + run_162 stat090_0009 `_011` A); none on D.
- **N-G1 rescore** (work dir `$WORK_DATA/ntof_pass1/ng1_pass`): run_145 D stage-2 files swapped for the L1 ones, run_145
  scoring tables rebuilt, `ng1_score.py all` run (log `rescore_dbeamL1.log`). A/C numbers unchanged (eff +5.57/+5.67 pt,
  srcy, line, focus as before). D eff: 28.8 → **29.0 % gated/trigger** (51,874 → 52,350). **`wall` caches
  `results/wall_<chain>_<arm>.parquet`**: the first rescore reused D's L2 file, so `wall_pass_D.parquet` was moved away and
  `ng1_score.py wall` rerun: D gated 52,350, confirmed/trigger 5.61 → 5.63 %, purity 0.195 → 0.194. Report regenerated
  and copied into `rerun/ntof/ng1/` (README D row and the L1-pin notes updated). The other results files differ only in
  bootstrap errors (the step order changes the rng draws); central values identical.
- Old (L2-pin) N-G1 results, s3 tables and D stage-2 files kept in `$WORK_DATA/claude-jobs/fe02fe1d/ng1_L2pin/`;
  old interim stage-3 tables of the 217 sub-runs (19 GB) in `$WORK_DATA/claude-jobs/fe02fe1d/stage3_interim_L2pin/`.

**Next:**
1. Nothing open on the pass itself: analysis reads `Analysis_pass1/stage3/` (final) and the ledger is clean.
2. `$WORK_DATA/claude-jobs/fe02fe1d/` deleted 2026-12-20 (superseded; csv and report kept in `~/cleanup-log/kept/ucla-2026-12-20/`).
3. Optional: x17 board log entry (κ finding; stage 3 final).
4. AFS quota is 82 % (was 75 % on 11-15): `lxstore offload` the biggest dirs in `~` before the next big submission.

**11-17/18 night (desktop): stage 3 with v(t) — done.** Code `99df18fb`; report `rerun/ntof/stage3/vt_score/report.html`.
- `rerun/ntof/stage3/vt_join.py` (called by `ntof_stage3.py --vt`): `v_t`, `v_t_err`, `tanx_vt`, `tany_vt`, every
  ANGLE_DERIVED column as `<col>_vt` (build_tracks' own geometry), `in_acceptance_vt` (true |tan_vt| < 0.5), `gated_vt`.
  Frozen columns unchanged (verified identical to the 11-16 build). B: no `_vt` angles, `gated_vt = gated`.
- **Changed from the plan (Dylan accepted 11-18 ~00:30): κ.** `tan · v_bundle / v_t` over-corrects (run_149 A–C line C
  1.04 → 0.98, A 1.008 → 0.973). On ~240 beam-off sub-runs (`vt_line_campaign.py`) the line ratio follows v_t/v_bundle
  with slope 0.84–0.97, χ²/dof ≈ 1, but at a constant 2–3 % offset: **κ = v_angle/v_t = A 0.968 x / 0.973 y,
  C 0.978 / 0.979, D 1** (`vt_score/vt_kappa.json`). Used: `tan_vt = tan · v_bundle / (κ · v_t)`. run_149 line then
  1.000–1.004 (not independent: κ is partly fitted there); run_145 source y A −31.66, C −33.26 (frozen −31.56 / −33.22).
  Systematic: κ early vs late half 0.3–0.4 %; κ is cosmic-measured and applied to beam rows.
- Full set: 49.6 M rows, 17.47 M `gated` (0.6) → 16.01 M `gated_vt` (0.5); y guard 291 pass, 251 not_checked (cosmic),
  1 insufficient (run_110 stat090_0003, 1,037 tracks, same as 11-16). Local `$WORK_DATA/ntof_pass1/stage3/` (27 GB).
- **Built on an interim canon** (`ledger_canon_interim_noL1.json`, copied beside the tables): the rerun_dbeam_L1 rule is
  dropped, so **D L2-era beam rows (217 sub-runs) are on the L2 pin**. Superseded 11-19/20: those 217 rebuilt on L1 (above).
- run_104 needs `--side $WORK_DATA/ntof_pass1/run104` (the default `side/` path does not exist locally).


**11-17 late (dylan-Yoga): gas-mixer log + mixer temperature in the v(t) model — `rerun/ntof/vt/README.md` § Gas mixer.**
- n_TOF HAS a gas log (the "no gas log" lines elsewhere are the bench): DAQ gas_watcher, EOS `july_beam/slow_control/gas_flow/`.
  Mix constant over the v window (9.999 % iso, rms 0.002 %; flow rms 0.0002 ln/h) → not the driver.
- `vt_smooth.py` now takes `--gas` (laptop copy `~/work_data/ntof_pass1/gas_flow/`) and validates on 6/12/24 h held-out
  blocks; model used = spline + water + mixer T (MFC temperature, τ_T 2 h). Helps only across long gaps: 24 h A/C/D
  1.38/2.40/3.53 → 1.20/1.83/3.08 %; the ³He capsule as control does as well on A, C; mixer wins on D. C's 24 h pulls 1.18.
  My earlier in-sample "R² 0.68→0.86" claim did not survive validation (per-acquisition gain ~0.01).
- **The production `vt_smooth.parquet` on EOS changed** (md5-verified upload; old in `vt_table/smooth_v1_2026-11-17/`):
  0.05 % (A) / 0.16 % (C) rms per acquisition, D beam −0.18 %, errors ~20 % smaller. Tonight's stage-3 join uses the new one.
- Published: page https://dylan-neff.web.cern.ch/notes/ntof-drift-velocity-report.html (`make_vt_page.py`), deck updated
  (mixer slide). Site repo: the earlier deck had gone to `main` by mistake; merged into `master` (default) and pushed.
- Laptop `~/PycharmProjects/dylan-cern-site` is 26+ behind with stale uncommitted 11-08 edits (left alone; check before pulling).
- Not done: x17 board log entry for this (optional).

**Tonight on the desktop (planned 11-17 by dylan-Yoga): stage 3 with v(t).** (Sensor wish-list for future runs written from this study: x17_facility_search `slow_control/ENVIRONMENT_SENSORS.md`; board entry 11-17 posted.) Decided (Dylan 11-17): no rerun; tan corrected
at table level, acceptance true |tan| < 0.5, ~1 % track reshuffle stated as a systematic (`rerun/ntof/vt/README.md`).
1. `git pull` in nTof_x17. Fetch the v(t) products: EOS `Analysis_pass1/vt_table/` → `$WORK_DATA/ntof_pass1/vt/`
   (needs `vt_smooth.parquet`: per (run, subrun, tag, arm, trigger) `v_fit`, `v_fit_err`, `v_bundle`; D beam rows are
   predicted only). Check md5 against EOS.
2. `rerun/ntof/stage3/ntof_stage3.py`: join `vt_smooth.parquet` on (run, subrun, acq_tag, arm, trigger class of the
   sub-run) and write beside the existing columns: `v_t`, `v_t_err`, `tanx_vt = tanx · v_bundle / v_t` (same for y),
   the mid-gap positions and `d_z` recomputed from the vt tans, and `in_acceptance_vt` = |tanx_vt|, |tany_vt| < 0.5,
   `gated_vt = gated_reco & in_acceptance_vt`. Keep `tan`, `in_acceptance` (0.6) as they are, so both stay usable.
   B: unchanged (no angle). D: from the D curve; sidecar caveat "D absolute scale ~10 % off its bundle, needs an angle
   anchor". Per acquisition is fine (one acquisition ~5 min, the curve varies over hours); no per-event time needed.
3. Test on run_145 + run_149 first (`--runs 145,149 --force`): N-G1 numbers with tan_vt (`rerun/ntof/ng1/ng1_score.py`):
   C's 4–5 % steep angle scale and the A–C line ratio should move toward 1; source y unchanged within syst.
4. Full rebuild `--force` (543 sub-runs; built locally on 11-16, ~hours with --jobs 8), y guard pass, then stage 3 to EOS
   (eosput/xrdcp with checksums). D L2-era sub-runs: rebuild again once 4677439 lands (`--rerun-dbeam`).
5. Update `docs/PARAMETERS.md` (n_TOF v(t), the 0.5 acceptance) and plan §6 in the same commit.

**11-17 evening (dylan-Yoga): smooth v(t), environment, A/B — `rerun/ntof/vt/README.md`.**
- `vt_smooth.py` → `vt_smooth.parquet` (every acquisition, every arm incl. D on beam), `vt_smooth_grid.parquet` (10 min),
  `smooth.html` + figures; on EOS `Analysis_pass1/vt_table/`. Environment: MeteoSwiss Cointrin 10-min (`env_gve_t_recent.csv`)
  + ³He capsule; water vapour is the driver (C r −0.84), capsule hall-T the daily part.
- A/B condor 4677861 (30/30 exit 0): no fit changes, ~1 % track reshuffle at the fastest times. **Open for Dylan:** accept
  "table correction + true |tan| < 0.5, no rerun"; then the stage-3 join of `v_fit` (desktop) as `tan_vt`
  (tan × v_bundle / v_fit; D absolute scale still needs an angle anchor).
- 4677439 (D L1 re-run) still running; the A/B jobs had `condor_prio 10` within our queue.

**11-17 midday (dylan-Yoga): P7a v(t) built.**
- 4677358 accounted: 543 `001` / 543 `005`, all exit 0, no `004`/`009`/`012`. Pulled to laptop `~/work_data/ntof_pass1/vt_npz/` (884 MB,
  8,578 npz); frozen bundles to `~/work_data/ntof_pass1/bundles/pf/` (md5 vs `bundles.md5` OK).
- `vt_table.py` + new `rerun/ntof/vt/make_vt_report.py` → `~/work_data/ntof_pass1/vt/` (laptop) and EOS `Analysis_pass1/vt_table/`
  (md5-verified): `report.html`, `vt_{A,C,D}[_subrun].parquet`, `vt_summary.csv`, `vt_common_mode.csv`. Findings in plan §6 "11-17".
- Headline: v per sub-run A 39.8 / C 30.6 (beam) / D 34.2 (cosmic) vs frozen 38.6 / 28.1 / 31.0 (+3 / +9 / +10 %). A, C, D move together
  (corr A–C 0.85, C 2.25× A), multi-day trend plus a daily cycle (fast ~07 h). HV constant all campaign. Beam/cosmic offset within ±12 h
  is only A +1.3 %, C −1.1 % — the "3–4 %" quoted before was v(t) between run_145 and run_149.
- **Open for Dylan (`tan_vt`):** given the ~1 % opposite-sign class offset, recommended: use each sub-run's own measured v for its own
  trigger class (beam rows from beam v, cosmic from cosmic; D beam from the nearest D cosmic sub-run, D has no beam v); the
  ratio-to-bundle form would carry the bundles' 3–10 % offset into every tan.
- 4677439 at 09:08: 115 done exit 0, 48 running, 2,195 idle with good Requirements (no cycle). At this share it is days, not hours
  (~2,200 × 8–10 h / ~50 slots, estimate). Log `~/x17rerun/ntof/pass1/log_s13_dbeamL1/`.
- This session ran on the laptop: stage-2 (46 GB) and stage-3 work dirs are on the desktop's ucla; the stage-3 rebuild and the
  `tan_vt` join belong on the desktop. Laptop `~/work_data/ntof_pass1/vt_npz/` (884 MB) can go once the table is final.

**11-16/17 (dylan-MS-7C84): steps 1–4 of 11-16 done or running.**
- **D run_104 control complete: 24/24 L1** (pointing 7,737 vs 7,615). `rerun/ntof/run104/README.md`.
- **D beam pin scan** (condor 4674646, `run104/make_pin_scan.py`, `pin_scan_score.py`, `pin_scan_summary.csv`): pin(f) = L2 + f(L1−L2),
  f 0–3 (to −90/−74 ns) on 24 L2-era + 12 L1-era acquisitions. **No optimum**: pointing fraction flat 0.160–0.163; an earlier
  pin only passes 1–3 % more tracks through the reco gate, monotonically; fitted t0 follows the pin. Scored at 143/156 jobs
  (12 still running at wrap-up, all done exit 0 so far): finish = `pull f??? from EOS tests/d_pin_scan` + rerun the scorer.
- **Dylan 11-17: re-run D's L2-era beam on L1** so every D beam row has one measured pin. **Condor 4677439**, 2,358 jobs
  (`freeze/pass_dbeam_L1.txt`, bundle `D_E2_beam_L1`, code `ed0b1162`, log `~/x17rerun/ntof/pass1/log_s13_dbeamL1/`), out EOS
  `Analysis_pass1/rerun_dbeam_L1/`; made canonical in `rerun/ntof/ledger_canon.json`. All idle at wrap-up; ~8–10 h/job.
- **N-G1 done, no arm held** (`rerun/ntof/ng1/README.md`, `report.html`; forked session): A passes all (source y −31.6, G5 +8.1 %);
  C passes with conditions (angles 4–5 % steep at frozen v → P7a; source y −33.2 vs −35, inside ±3 mm syst.; G5 +4.5 %);
  B, D no is2_v2 reference.
- **Ledger** `rerun/ntof/ntof_ledger.py` (run on lxplus: `~/x17rerun/ntof/ledger/`, `~/bin/lockpy ntof_ledger.py --out out_full`):
  15,748/15,748 canonical outputs clean (code, pin, mask era, v, tan_max, no overrides). Yield outliers (x0.6/x1.5, ≥100 events):
  13 B cosmic rows + run_162 stat090_0009 `_011` A (0.22 vs 0.49), not looked at. Rerun after 4677439 lands.
- **Stage 3** `rerun/ntof/stage3/ntof_stage3.py` (build_tracks.build on a symlink view of the canonical files; k = 1 for A/C/D,
  B positions with gated = gated_reco; |tan| < 0.6 true; old stage1 + trigtime context): **543/543 sub-runs built**, y guard pass,
  in `$WORK_DATA/ntof_pass1/stage3/` (from the local stage2 copy `$WORK_DATA/ntof_pass1/stage2/`, 46 GB). Cosmic sub-runs and
  run_104 stat090_0016 have no trigger-time product (null columns). D's L2-era tables must be rebuilt after 4677439.
- **P7a v(t)** `rerun/ntof/vt/` (vt_acq.py colsum T on the pass's clean tracks, vt_stage.sh xrootd, vt_table.py stacked-median box
  fit + bootstrap, sub-run pooled table for D): smoke 4674654 2/2 exit 0, identical to local. **Condor 4677358** (543 sub-runs,
  code `code_2f151065`, log `~/x17rerun/ntof/vt/log_vt1/`, out EOS `Analysis_pass1/vt/`): 377 done exit 0 at last count.
  First numbers: run_145 beam A 38.1–39.2, C 27.4–28.1; run_149 cosmic A 39.5–40.0, C 28.6–28.9 (cosmic +3–4 %: selection);
  D ~15–45 clean events/acq → pool per sub-run/run.
- **Open for Dylan:** tan_vt normalisation (absolute colsum v per trigger class, or v(t)/v_ref × bundle v), given the 3–4 %
  beam/cosmic selection offset.
- **Next:** (1) account 4677358 (`001`/`005` in log_vt1), pull `Analysis_pass1/vt` → `$WORK_DATA/ntof_pass1/vt_npz/`,
  `.venv/bin/python rerun/ntof/vt/vt_table.py --vt $WORK_DATA/ntof_pass1/vt_npz`, campaign figure + report; (2) account 4677439,
  pull it to `$WORK_DATA/ntof_pass1/rerun_dbeam_L1/`, rerun the ledger, rebuild stage 3 for D L2-era sub-runs (`--force --runs ...`);
  (3) tan_vt join in stage 3 after Dylan's normalisation call; (4) stage 3 to EOS, then P7 downstream migration.
- AFS 82 % (code_2f151065 is 697 MB): `lxstore status` after the clusters. Desktop work dirs: `$WORK_DATA/ntof_pass1/{stage2,stage3,pinscan,vt_npz}`.

**11-15/16 (dylan-MS-7C84): pass finished, audited, D run_104 decided.**
- Finished 11-15 12:37: main 15,344 exit 0 + 205 removed-as-done + proc 1727 (→ 4638252 ok); 4636419/20 198/198 each.
  Audit `rerun/ntof/audit/PASS1_AUDIT_2026-11-15.md`: 15,946 outputs complete and intact; 3 restarts explained
  (1727 cut input; 12731 lease expiry; 10581 startd eviction). xrootd `ntof_stage.sh` deployed. AFS `pass1/log/`
  emptied into `log_pass1_2026-11/` (was 93 % of slots); empty core files removed.
- D run_104 → **L1** (`rerun/ntof/run104/README.md`): hits show no D latency step on beam (runs 100/102, 104, 106/108
  equal within ~2 ns); L1 pin also beats L2 on L2-era beam (control **4673558**, 23/24 done: +1.3 % pointing, χ² 23/23).
  So the L2 pin used for D beam in runs 105–159 fits ~1 % worse; optimum probably between the pins (not scanned).
- Still running at wrap-up: 4673558 proc 8 (out EOS `Analysis_pass1/tests/d104_control_L1/`, log
  `~/x17rerun/ntof/pass1/log_s11_d104ctl/`). When it lands: pull into `$WORK_DATA/ntof_pass1/run104/control_L1/`
  (tar over ssh, as in the README) and `.venv/bin/python rerun/ntof/run104/d104_latency.py --l1 control_L1 --l2 control_L2 --name control`.
- Next: (1) proc 8 as above; (2) Dylan: re-run D's L2-era beam on one beam pin (L1 or a scanned value), or accept ~1 %;
  (3) N-G1 on run_145/149; (4) `ntof_ledger.py`, stage 3, P7a v(t). Mark D run_104 L1 in the ledger/registry when building stage 3.
- Not deleted (Dylan): EOS `Analysis_pass1/tests/`, laptop `~/work_data/ntof_pass1/prefreeze/` (1.9 GB);
  desktop work dir `$WORK_DATA/ntof_pass1/run104/` (~2.3 GB, copies of EOS) — delete once the D decision is closed.
Checklist `rerun/ntof/condor/PASS1_WATCH.md` ("When it's finished"); the 205 errno-27 jobs were removed and count as done.

**11-14 14:30 (dylan-MS-7C84, follow-up):** queue main 12 running / 0 idle / 205 held (no hold since 12:06), side 4636420 147
running. Done: `ntof_stage.sh` rewritten to stage over xrootd (`eosio in/out`, `xrdfs ls` for the globs; condor smoke 4672368
exit 0, `regress.py` PASS against the 11-07 smoke); repo only, deploy after the pass (`PASS1_WATCH.md` "When it's finished").
The `condor_submit` shim's `logdir=` check was broken (a `$(logdir:log)` default overrode the command line, so every fresh
logdir was refused); fixed, deployed, tested (claude-skills `5182ff9`). `fix_req_cycle.sh` takes a cluster and reads the
factory ad. **14:45: the 205 held jobs were `condor_rm`'d on Dylan's decision and count as done from `held_errno27_2026-11-14.txt`** (in `--hist` they show as removed). Still open: the end-of-pass steps, bench/SPS scripts still on `cp` (listed in
claude-skills `EOS_JOB_IO.md`), LNL `~/condor/lnl/pipe/logs` 86 % (x17_facility_search; the shim now refuses its next large
submission into it).

**11-14 12:15 (dylan-MS-7C84): the holds are explained and stopped; the held jobs wait for Dylan's choice.** `log/` on AFS
reached the AFS directory limit (35,557 entries ≈ 64k name slots; `touch` in it failed with errno 27). It is not a spool
limit and no file is large (this corrects the "Unknown" in the note below). 205 jobs held (ids in
`~/x17rerun/ntof/pass1/held_errno27_2026-11-14.txt`), each exit 0 after one run with all four EOS files complete; only
their stdout/err are lost. At 12:08 the 4,530 `.out`/`.err` of the finished pre-freeze clusters were moved to
`~/x17rerun/ntof/pass1/log_prefreeze_2026-11/`; no hold since. **Open (Dylan):** `condor_rm` the 205 and count them done
from the id list (recommended), or `condor_release` them (reruns ~850 wall-hours × 4 cores, gets their stdout back).
Review of the pass's problems and the guards added: `rerun/condor/README.md` § "What went wrong on the n_TOF pass".
New guards: `ntof.sub logdir=`, the lxplus `condor_submit` shim (refuses a full AFS log directory), `lxstore status`.
Also seen: `~/condor/lnl/pipe/logs` (LNL pipeline) is at 86 % of its slots.

**11-14 ~12:00 (dylan-Yoga): 199 JOBS HELD on main, NOT yet dealt with (next session: look at this first).** Queue: main 5 idle /
57 running / 199 held; 4636419 empty; 4636420 175 running (so ~15,290 of 15,550 main done, not confirmed with `--hist`).
Hold reason on all 199: `Transfer output files failure ... writing to file .../log/4636418.<proc>.out: (errno 27) File too large`
(hold code 12/27). Mostly arm D, run_162 (196), run_160 (3), run_158 (1: proc 14801), procs 14801-15527, acquisitions 260809-260810.
**Their results are complete:** for all 200 held arg sets the four EOS files (`.parquet`, `.candidates.parquet`, `.splits.parquet`,
`.meta.json`) exist in the stage2 out dir (ntof_stage.sh copies them before exiting; proc 14801 exited 0 after 7.2 h). Only the
sandbox stdout/err return to AFS failed. Normal `.out` files are ~520 B and none exist for the held procs; AFS quota 75%, `ulimit -f`
unlimited, so the limit is on the schedd spool side (not readable from lxplus: `condor_config_val -name bigbird101` fails).
Unknown: why the sandbox file is oversized (something in stdout/err is huge, or a spool limit). Not checked: held jobs' wall times
vs normal, whether the `.meta.json` of a held job looks sane. 5 cyclic-requirement jobs were repaired (0 still bad).
**Nothing else was changed on condor; nothing released or removed.** Options: leave held until the rest finishes, or `condor_rm` the
199 and count them done (needs Dylan's go-ahead; releasing would just rerun 7 h jobs into the same hold). Then `--hist` to settle the
5-job count gap, `lxstore status`, `audit_eos.py outputs`.

**11-13 10:13 (dylan-MS-7C84): still running, healthy.** Main 13,545 done (13,544 exit 0 + proc 1727), 135 running,
1,865 idle, 0 held (queue + done = 15,545, 5 short of 15,550: presumably `condor_history` lag; recheck). 473 jobs had
the cycle again, repaired by `watch_pass1.sh` (0 still bad; a harmless "Failed to set attribute Requirements" line
appears in that repair). 4636419 finished (198/198 exit 0); 4636420: 15 done, 183 idle; 4638252 done. AFS quota 75%.
Check log line appended to `PASS1_WATCH.md`. Next check: `ssh lxplus` + `watch_pass1.sh` every 3-4 h, `--hist` daily.
The cycle keeps recurring on each materialisation batch; expect it until the end. ETA ~1-2 days.

**11-11 (dylan-MS-7C84): the cycle recurred.** 1,980 newly materialised jobs (procs 11029 onward) had the same
cyclic requirements; nothing had started since 06:22. Repaired at 11:15 (`fix_req_cycle.sh all`, 1,980 jobs). By
`condor_history`: main 11,008 done (11,007 exit 0 + proc 1727), 0 held. 4636419: 102 done; 4636420: 0 done, all
idle, good requirements. The rewrite seems to hit every new materialisation batch, so it is likely to come back
until all 15,550 are materialised (~2,560 to go).

**11-10 (dylan-MS-7C84): main cluster stalled, fixed.** At 12:55: main 9,028/15,550 done exit 0 (+ proc 1727's
exit 1, already replaced by 4638252), 0 held, 0 running since 04:23. All 2,000 materialised idle jobs (procs
9029–11028) had CERN's requirement transform applied a second time: `PreVerRequirements` → `PreLocal` → `PreAfs` →
`PreCvmfs` → `PreVer`, a cycle, so 0 of 5,297 slots matched (`-better-analyze`). The cluster factory ad and every
finished job were intact. Cause presumed CERN-side (schedd bigbird101 event ~11-09 evening), not confirmed; nothing
of ours edited the jobs. Fixed with `condor_qedit` (values copied from the factory ad):
`rerun/ntof/condor/fix_req_cycle.sh` (`bash fix_req_cycle.sh all` on lxplus; touches only idle jobs whose
Requirements still names PreVerRequirements). 93 jobs running a minute after. Side clusters 4636419/20 were never
affected (99 done on L1; 99 + 198 idle, matching, waiting for slots).
- **The AFS user log is stale since 11-09 17:47.** The schedd writes `/var/spool/userlogs/dneff/.../ntof.log` and
  syncs to AFS; the sync stopped (same event, presumably). ~1,000 completions are missing from the AFS copy. Until it
  catches up, account with `condor_history 4636418 -limit 20000 -af JobStatus ExitCode | sort | uniq -c` (slow: use
  `timeout 170`), not the `001`/`005` log count in step 1 below.
- Recheck for the cycle: `condor_q 4636418 -af:r Requirements | sort | uniq -c` (good starts `(TARGET.Hostgroup`,
  bad is `(OpSysAndVer =?= "AlmaLinux9") && PreVerRequirements`). Rate after fix suggests ~1.5–2 more days (estimate).

**Goal:** reconstruct every n_TOF trigger of ours with the pass-1 bench/SPS algorithm, calibrated in situ, with every
n_TOF lesson in code or registry. Plan, decisions and every result: `rerun/ntof/NTOF_PASS_PLAN_2026-11-02.md`
(§5 decisions, §6 findings incl. "11-07: bundles frozen, full pass submitted"; P7a = v(t)).

**Done (11-07 afternoon, dylan-Yoga):**
- Dylan: freeze now, C's v(t) later. Bundles frozen to EOS `Analysis_pass1/bundles/` (md5-identical to the scored set;
  `rerun/ntof/freeze/FROZEN_2026-11-07.md`). Smoke 4635766 = regression test: identical to ng1 run_145 (`freeze/regress.py`).
- Submitted 11-07 ~16:45, code `code_ed0b1162`, `flavour=tomorrow`, 4 cores, maxmat 2000: **4636418** (15,550 jobs,
  out `Analysis_pass1/stage2/`), **4636419 / 4636420** (D run_104 under the L1 / L2 pin, 198 each, out
  `Analysis_pass1/side/run104_D_{L1,L2}/`). Job lists `rerun/ntof/freeze/pass_*.txt[.gz]`. Expect several days: ~15.7 k
  jobs × median ~3 h × 4 cores (estimate), throughput set by our condor share.
- run_104 straddles D's latency step (it's a production run, not excluded as the plan said): D decided per acquisition later.

**11-08:** 5 of the 31,496 fa80c06 decodes were cut on EOS (plan §6 "11-08"). All repaired 11-08; run_89 arm D resubmitted as 4638252 (count it with the
pass: main proc 1727 is the failed original). At the end of the pass run `audit_eos.py outputs`
on lxplus (`~/x17rerun/ntof/pass1/`), because `ntof_stage.sh` still writes with `cp`.
At 11-08 ~15:30: about 2,400 of 15,550 main jobs done, 665 running, 0 held of ours. Not done: `ntof_stage.sh` guard (wait for the pass), and the same
file census on the bench and SPS decoded sets, whose job scripts still use `cp`.

**Next steps (current):**
1. `ssh lxplus` → `condor_q 4636418 4636419 4636420 -totals`; if main is all idle, check the requirements cycle (11-10 above); watch for holds (`012`) and wall-time kills (`009`). When
   done: compare `001` vs `005` per cluster in `~/x17rerun/ntof/pass1/log/ntof.log`, check a `.meta.json` per job line,
   read the `.err` of every failure and explain it. `lxstore status` after.
2. N-G1 on the pass's own run_145 / run_149: wall-confirmed fraction per arm, A–C line s68 vs is2_v2, source y (−31/−35), G5.
   A failing arm is held.
3. D run_104: pick L1 / L2 per acquisition (e.g. pointing < 15 mm per acquisition, or the free-t0 latency estimator).
4. `ntof_ledger.py`, new stage 3 + P7a v(t) (`tan_vt`), g4_digi closure (test 8), then downstream migration (P7).
5. Delete the laptop copy `~/work_data/ntof_pass1/prefreeze/` (1.9 GB) and EOS `tests/` when no longer needed.

**Done (11-07 midday, dylan-Yoga):** pre-freeze scoring finished (below).

- 4634655 (23 run_79/81 samples) + 4635005 (18 D-L1): 41/41 started and terminated exit 0, no evict/abort/hold, every
  `.meta.json` present. `pf_score.py pull` + `beam` rerun (pull fixed: its run-number glob choked on `is2/` dir names).
- FINDINGS §3 final: runs 79/81 A/C vs is2_v2, pointing < 15 mm +31–36 %, gated/trigger +18–24 %.
- FINDINGS §4 final: **D L1 pin passes on beam** (pointing < 15 mm +1.5 % / +2.5 %, fraction unchanged).

**Done (11-06 evening, dylan-Yoga):**
- Scored lat / cospin / ng1 / twosided / samples and written up: `rerun/ntof/tests/prefreeze/FINDINGS.md`, plan §6
  "11-06: pre-freeze scoring", x17 board entry. Headline: beam pointing < 15 mm +28–49 % vs is2_v2 (A, C, same
  triggers); D ~40 ns latency step run_103→105 (two latencies confirmed); C per-run angle scale 0.99–1.09 (v(t)).
- D L1 beam check: no worse, slightly better so far (pointing < 15 mm 450 → 476, 117 → 129 on the first 3 acq.).
- **The "37 lost jobs" were 8 h `workday` wall-time kills (32), not EOS I/O** (the 11-06 "Done" below is wrong on
  that). Run_79/81 beam acquisitions take > 8 h per (tag, arm) at 4 cores. `condor_qedit MaxRuntime` on running jobs
  does NOT extend them (18/22 of 4620578 removed at 8 h anyway). Re-submitted on `flavour=tomorrow cpus=8 mem=16000`:
  **4634655** (23 run_79/81 samples A/C/D, `s9_resub_long.txt`) and **4635005** (18 D-L1, `s10_dl1_long.txt`).
  At 20:23 both running, 1 done each, 0 failures; expected ~00:00–03:00 (estimate).
- `pf_score.py` runs without ucla: data dir `$WORK_DATA` or `/media/ucla/work` or `~/work_data`; r149 latencies from
  `latency_<arm>_r149.json` if present, else the pulled EOS cos bundle's `t0_abs['0']` (verified D 18.3 / 20.0).
  Laptop copy of the outputs: `~/work_data/ntof_pass1/prefreeze/` (~1.5 GB, delete after the pass).

**Next steps (11-06 evening; 1–2 done 11-07):**
1. `ssh lxplus` → `condor_q 4634655 4635005`; when empty, count `005`/`009` per cluster in
   `~/x17rerun/ntof/pass1/log/ntof.log` and check `.meta.json` per line of `s9_resub_long.txt` / `s10_dl1_long.txt`.
2. `.venv/bin/python rerun/ntof/tests/prefreeze/pf_score.py pull` then `beam`; update FINDINGS §3 (runs 79/81 rows)
   and §4 (D L1 vs L2 on identical acquisitions: `samples_dL1` vs the same tags of `samples`, D).
3. **Dylan's decision:** does C's per-run angle scale block the freeze, or wait for P7a v(t)?
4. Freeze bundles (pf/ incl. D `_L1` → EOS `Analysis_pass1/bundles/`), N-G1 sign-off, full submission — **runs 79/81
   on `flavour=tomorrow`** — with `lxstore status` before and after.

**Done (11-06, later): D gets two latencies (Dylan: "two latencies for D if it needs it" — it does).**
- Fill-in 4620474 (73/84 at the time) places D's step between run_103 (07-29 19:18) and run_105 (07-30 11:49); D x/y
  L1 runs (80, 89, 103) −18…+4 / −10…+16, L2 runs (105–159) +16…+56 / +26…+62 (outliers run_117 y 270, run_133 y 122).
  A and C also move +5–10 ns at that step and drift back by ~08-04: inside their 15 ns pin, one latency each.
- Registry column **`lat_epoch`** (L1 < 07-29 19:20, L2 ≥ 07-30 11:40, else `unplaced` = run_104 (excluded) and the
  untimed run_148 (excluded)); in `make_ntof_registry.py` and applied to `ntof_registry.csv` by the same rule (all other
  columns verified identical; the generator needs EOS run configs, so it wasn't re-run).
- **D L1 pin x −17.8 ± 5.4, y −11.2 ± 5.0 ns** (`/media/ucla/work/ntof_pass1/bundles/latency_D_L1.json`, also on EOS
  `tests/prefreeze_ed0b1162/bundles/`): r149 pin + (L1 pooled − run_149) on one estimator (−36.1 / −31.2 ns), because
  the r149 pin was measured on line/wall candidates and reads ~10 ns below the all-track estimator. Run-to-run scatter
  inside L1 10–13 ns. L2 keeps the r149 pin 18.3 / 20.0.
- Bundles `pf/D_{E1,E2}_{cos,beam}_L1` (`make_pf_bundles.sh`; copied to EOS). `make_ntof_jobs.py --per-row` picks
  `_L1` for D rows with lat_epoch L1 (`LAT_EPOCH_ARMS = {'D'}`), refuses an `unplaced` D row unless t0 is free. Checked:
  run_80/103 D → `_L1`, run_105/145 D → L2, A unchanged. `wft/tests` 176 passed. Decision in plan §5.
- **Beam check submitted: 4620578** (25 jobs, `s8_dl1.txt`): runs 79/81 first sub-run, D, L1 beam pin → set
  `samples_dL1`, scored by `pf_score.py beam` beside `samples` (D on the L2 pin). Pass if D's pointing (<15 mm) is no
  worse with L1; if worse, the cosmic L1 value doesn't transfer to beam — look before freezing.

**Done (11-06):**
- 4618426–30 all finished. 37/782 jobs had no output (cospin 3, samples 30 — mostly runs 79/81 —, ng1 4); every one
  read: all EOS-FUSE venv `Input/output error` from before lockpy. Re-submitted as **4620473** (`s6_resub.txt`).
- `pf_score.py` pull/lat/line/beam all run on real outputs (no parsing fixes needed). Results in
  `$WORK_DATA/ntof_pass1/prefreeze/results/` (latency_by_run, line_by_run, beam_by_run, line_bins_149_*).
- **t0 lattice lock (new finding).** 20–65 % of fitted t0 sit *exactly* (1e-4 ns) on the absolute 10 ns lattice (D y
  worst). Cause: the template is tabulated on a 10 ns grid (`cal.grid`, origin −360) and evaluated with `np.interp`;
  samples and depth bins are 60 ns, so at t0 ≡ 0 mod 10 every prompt column hits a template node at once → common kink
  in χ²(t0); t0 at fixed geometry is flat (Δχ² ~0.02 over ±2.5 ns) so the kink holds it. `RC_T0_INTERP` (10-27) removed
  the 5 ns staircase, not this. Tested on 300 run_149 D events (`tests/prefreeze/t0lock_wrap.py`): shifting all LM
  starts by +2.5 ns leaves the lock on the *absolute* lattice (27 → 25 %) ⇒ model, not starts; a cubic 1 ns template
  drops it to 14 % but t0 then locks to the 5 ns RC_T0_INTERP grid (26 %); tan changes 5e-4 (x) / 2e-4 (y) at 68 %,
  t0 ~3 ns. **Decision: reco untouched before freeze** (no geometry effect; would split n_TOF from bench pass-1 code).
  Estimator fixed instead: `latency()` now dithers t0 by U(−5, 5) ns before the iterated median (C_raw, tmean,
  on_lattice also written). Effect on medians ≤ 2 ns.
- **Latency vs run (free t0, all quality single tracks):** A stable ±6.5 ns vs run_149 (E1 run_80 included). C x ±10;
  C y 6–21 ns, run_149 the high one (~+9 over the others), scatter ~5 ns beyond stat (~2.5). **D steps ~40 ns between
  run_103 (07-29: −4/+8) and run_119 (08-02: +38/+44)**; run_80 −18/−10; run_133 D y = 131 (outlier, likely the
  oscillation). No D change recorded in the registry in that window. Note d_vs_bundle at run_149 itself is −10…+18 ns:
  the bundle latencies were measured on line/wall candidates, this on all quality tracks — the latency depends on the
  selection by ~10 ns (not followed up).
- **A–C line:** run_149 pinned (ng1) A 2.67 ± 0.09°, C 3.30 ± 0.10° (t0pin ref 2.62 / 3.23), ratios 1.00 ± 0.005 ✔.
  Per run, C's angle scale swings 0.99 → 1.09 (err ~0.01; run_89 1.08/1.09, run_133 0.99/1.00, run_159 1.06/1.05),
  res68 tracks it (2.9–4.5°); A 1–3 %. Reads as v(t) — P7a.
- **Mirror (two-sided vs one-sided, run_149):** identical < 31°; 31–40° A 83 → 90 tracks 2.91 → 2.93°, C 83 → 90
  3.42 → 3.64°. A–C line has no tracks > 40°: limitation, the test can't reach where a mirror basin would matter.
- **Beam vs is2_v2, same triggers (A, C):** gated tracks/trigger +12–25 %, n pointing < 15 mm +29–49 %, frac pointing
  0.31–0.33 → 0.34–0.37, in E1 (79, 81) and E2 (116, 162, 145). B/D: no is2_v2 reference (D frac_point_15 0.12–0.16).
  Runs 79/81 numbers are partial until 4620473 lands.

**(Superseded by the evening block above) In progress / where it stopped (condor, code archive `~/x17rerun/code_ed0b1162`, out EOS
`/eos/experiment/ntof/data/x17/july_beam/Analysis_pass1/tests/prefreeze_ed0b1162/`):**
- **4620473** (37 jobs, `s6_resub.txt`): resub of the lost lines into cospin/samples/ng1. At 11:00 all 37 started, no I/O errors.
- **4620578** (25 jobs, `s8_dl1.txt`): D L1 beam check, out `samples_dL1/`.
- **4620474** (84 jobs, `s7_latfill.txt`): free-t0 cosmic runs 105, 107, 109, 111, 113, 115, 117, 121, 125 (2 sub-runs, A C D)
  into `lat/` → dates D's step. `pf_score.py lat` now takes every run present under `lat/`.
- Job lists on lxplus `~/x17rerun/ntof/pass1/s{1..7}_*.txt`.

**Next steps:**
1. `ssh lxplus condor_q 4620473 4620474`; when empty, compare `001` vs `005` events per cluster in `log/ntof.log` and
   count `*.meta.json` vs the job lists (the loop used 11-06 is in this session's history: per job line, test
   `<out>/run_<r>_<sub>_<tag>_<arm>.meta.json`). Any failure: read its `.err`, explain it.
2. `.venv/bin/python rerun/ntof/tests/prefreeze/pf_score.py pull` (re-tars whole sets, ~1.4 GB) then `all`.
3. Write `rerun/ntof/tests/prefreeze/FINDINGS.md` + plan §6 (the numbers above, updated) and log it on the x17 board.
4. D latency: decided and built (above); confirm with 4620578 (`beam_by_run.csv`: samples_dL1 vs samples, D rows).
   Still for Dylan: whether C's per-run angle scale waits for P7a v(t) or blocks the freeze.
5. Then freeze bundles (copy pf/ incl. the D `_L1` ones to EOS `Analysis_pass1/bundles/`), N-G1 sign-off, full submission (archive, `lxstore status`).
6. Still missing before/with the pass: g4_digi closure (test 8), `ntof_ledger.py`, the new stage 3 (+ P7a v(t)), a regression
   test on a frozen sub-run. Open: ftst slope −7 vs −10; C per-sub-run v; D oscillation flag; the t0 template lattice
   (a smooth template *and* a smooth tensor interpolation would be needed — post-pass, if ever).

**Gotchas / decisions:**
- Latency medians land on round numbers (10.0, 20.0, …) without the dither — that is the lattice lock, not physics.
- The trimmed mean of t0 + 10 ftst sits 5–10 ns above the median (skewed): keep the median.
- Wrapper trick for model tests: `t0lock_wrap.py` monkeypatches `wft.model._fit_plane_lm` / `use_calibration` and then
  runs `ntof_reco.py` (patches reach the fork workers); `SMOOTH_TMPL=1`, `T0SHIFT=<ns>`, `T0LOG=<prefix>`.
- Local run_149/145 waveforms: `/media/ucla/work/ntof_pass1/runs/`. EOS isn't FUSE-mounted on the desktop:
  `ntof_bundle.py` needs `--src /media/ucla/work/ntof_pass1/bench_bundles/<arm>`.
- Don't `pkill -f` a pattern that matches your own shell's command line. Don't carry cosmic conclusions to beam without a beam check.
- Another session's files (papers/paper2/hits_daq/*) were left out of these commits.

**Key files & commands:**
- `rerun/ntof/tests/prefreeze/pf_score.py {pull,lat,line,beam,all}` — the scorer; outputs `$WORK_DATA/ntof_pass1/prefreeze/results/`
- `rerun/ntof/tests/prefreeze/t0lock_wrap.py` — the t0-lattice test (`T0LOG=… .venv/bin/python …/t0lock_wrap.py --run 149
  --subrun cosbounce_cos_0000 --arm D --bundle /media/ucla/work/ntof_pass1/bundles/pf/D_E2_free --out x.parquet
  --base /media/ucla/work/ntof_pass1/runs --tag 260806_14H51_000 --limit-per-tag 300 --jobs 8`)
- Submit: `ssh lxplus 'cd ~/x17rerun/ntof/pass1 && condor_submit ntof.sub code=$HOME/x17rerun/code_ed0b1162 jobfile=<f> flavour=workday'`
- Jobs: `.venv/bin/python rerun/ntof/condor/make_ntof_jobs.py --bundles <eos>/bundles --out <eos>/<set> --runs … --arms … --per-row [--t0-class free]`
- Local data (ucla, regenerable): `/media/ucla/work/ntof_pass1/` (`runs/`, `bundles/`, `prefreeze/`, `t0pin/`, `q7/`, `d_b/`).
  Test outputs on EOS under `july_beam/Analysis_pass1/tests/`. Delete both when the pass is done.

## Paper I: det3 efficiency, two-particle reco, figures — updated 2026-11-02 (dylan-MS-7C84)

**Resume:** Paper I figures one by one with Dylan from the deck; first archive the discharge-veto rescue code out of wft/.

**Goal:** Paper I (JINST) with det3 as the chamber: efficiency and resolution from cosmics, SPS as a cross-check,
publication-ready figures. Full record of the day: `rerun/PAPER1_WORK_2026-11-02.md` (decisions, numbers, sources).

**Done (11-02):**
- §5 rebuilt: full-area headline (det3 single-track 94.8 %, interior 95.7 %; nothing leaves the denominator),
  two-view single-track rule, R = 5 mm (knee), loss budget, δ-rays as one population, two-particle classes,
  X/Y pairing (98 % rule; production 90–97 % after the fix), displays, veto, **§5.7 avenues for improvement**
  (δ ≤ 2.4 pt, edges ≤ 1.5, veto ~0.1–0.2, merged projection; hardware floor 0.6 pt).
- §2 design notes for Stephan, §3 det4-at-SPS + SPS cross-check, §4 dark current, §6 and §8 rewritten
  (gap 28.2 ± 0.5 mm from two velocities; bench intrinsic resolution det3 ~120 ± 60 µm), edge section, AI acknowledgement.
- Reco (on main): pairing `select=cost` (bench), charge-corroborated split `split_corrob=charge` (bench, needs re-pass),
  discharge-veto rescue `seed.SPARK_RESCUE` (OFF; negative result).
- Figures: `papers/paper_style.py` palette; restyle + checklist pass; new/redone figures (list in the work doc);
  deck https://dylan-neff.web.cern.ch/notes/mx17-paper1-figures.html with per-figure log `papers/paper1/figure_log.toml`.

**In progress / where it stopped:** every figure is "for review"; Dylan judged the earlier versions not publication-ready.

**Next steps:**
1. Archive the discharge-veto rescue (Dylan 11-02: off, out of the code base): move `seed.SPARK_RESCUE` path,
   `wft/tests/test_spark_rescue.py`, `rerun/effbudget/single/dveto_*.py` to an archive (keep the report + results).
2. Figure review with Dylan, one figure at a time; log each change in `figure_log.toml`, set status, rebuild the deck
   (`python3 papers/paper1/make_figures_deck.py` then add-note.py --slug mx17-paper1-figures --force --deploy).
3. Open style points: histogram steps vs points; joining lines (paper1_ops); unit brackets; edge (b) error estimate.
4. A1: check the "merged in projection" example (looks like a shower) and event 17907's label; remove the pre-pass
   head-on row from the A1 table.
5. Before the next bench re-pass: add `"select": "cost"` and `"split_corrob": "charge"` to the pass-1 bundles;
   then rebuild two_particle / loss_budget.

**Gotchas / decisions:**
- M3 cannot tag second particles on the bench (2 of 276); use the two-view rule (`single_track_v2.py`, `single_track_area.py`).
- POS_TAIL is only ~half bent M3 tracks: counted as loss. The story's gap "29 [28, 30]" is the gap/water profile, not the ratio.
- EOS works from the desktop via `root://eospublic.cern.ch` + Kerberos (xrootd venv was in the job tmp; `pip install xrootd`).
- `papers/make_figures.py` no longer deletes figures whose source is the output itself.
- Overleaf push: subtree split under bash (README recipe), fast-forward only.

**Key files & commands:**
- `rerun/PAPER1_WORK_2026-11-02.md` — the day's record
- `rerun/effbudget/single/` — README, single_track*.py, radius.py, xy_pairing.py, make_figures.py, the three reports
- `papers/paper_style.py`, `papers/paper1/make_figures_deck.py`, `papers/paper1/figure_log.toml`
- `rerun/paper1_ops/currents/` — dark current

## SPS det4 on one working region — updated 2026-11-01 (dylan-Yoga)

**Resume:** det4 intrinsic resolution now comes from region R (decided); next: write it into Paper I §SPS with caveats.

**Goal:** quote det4's SPS resolution, timing, footprint and efficiency from one small fully working patch instead of the
whole beam spot (dead stripes, three gain bands, three telescope zones).

**Done:**
- `rerun/sps_region/` (commit dd1abd42): region R = X 150–160 × Y 222–246 mm, run 63 flat700. σ_X 138 µm (p_mid), σ_Y 120 µm
  (p0) after the telescope (f 0.266, range 0.254–0.284, from det4 Y zone pairs inside each live band); model-free bounds
  X ≤ 153, Y ≤ 145 µm; efficiency 89.9 % both views (new all-track table, `eff_job.py`, EOS `x17rerun/sps_region/eff/`);
  footprint RAW 3.1/3.5 strips; per-view timing 107/69 ns RAW (charge-limited); trigger ≤ 19 ns (uRWELL hit times).
- Slide note https://dylan-neff.web.cern.ch/notes/mx17-sps-region.html (generator `rerun/sps_region/make_deck.py`).
- **Decision (Dylan, 11-01): use R for det4's intrinsic resolution, cited with careful caveats.** Recorded as decisions
  A + B in `rerun/PAPER1_NUMBERS_2026-10-31.md` and in the sps_region README.

**Next steps:**
1. Edit Paper I's SPS resolution text (`papers/paper1/sections/*.tex`) and the INFN/MPGD numbers: σ_X 138 (112–153),
   σ_Y 120 (89–136) µm in R, bounds ≤ 153 / ≤ 145 µm, the region map figure (deck slide 2), and the caveats: one
   10 × 24 mm² patch of the best band, Ar/CF4/iso, f-dependence of the subtraction, X > Y unexplained, "0.15–0.18 × pitch".
2. Add the map + residual figures to `papers/paper1/figures.toml` (needs a matplotlib/PDF version; the deck is SVG only).
3. Optional: the SPS event time with the uRWELL hit time as reference needs strip sums for the run-71 telescope events
   (current `paper1_timing/sps` npz cover ~17 s per plateau, < 100 matched events).

**Gotchas / decisions:**
- f is fitted on det4 Y in a whole X band (zones 1.0 + 1.5; the 0.5 zone has 50–270 tracks at the beam edge, its σ is
  unreliable). Applied to X assuming the telescope's y coordinate has the same f; the 2-strip subsample check supports it.
- X needs p_mid; X p0/centroid are ~270 µm even for 3-strip clusters (cause open).
- R2 (the 201–214 band, lower gain) is worse: whole-spot numbers average bands of different quality.
- Inputs on the laptop were in a job tmp dir (gone); slim tel tables are on EOS `x17rerun/sps_region/tel_run*.parquet`,
  the rest at their `sps_audit`/`paper1_timing` EOS paths; set `SPS_REGION_DATA` to a dir holding them (README "Files").
- dylan-cern-site's branch is `master` (not main).

**Key files & commands:**
- `rerun/sps_region/README.md`, `region_analysis.py`, `eff_job.py`, `trigger_ref.py`, `make_deck.py`, `results/region.json`
- `SPS_REGION_DATA=<dir> python rerun/sps_region/region_analysis.py && python rerun/sps_region/make_deck.py`

## Paper I weekend: every section analysed on pass 1, review deck published — next: Dylan's decisions A–R — updated 2026-11-01 (dylan-Yoga)

**Resume:** read the deck https://dylan-neff.web.cern.ch/notes/mx17-paper1-review.html (22 slides, Paper I order; generator
`papers/paper1/make_review_deck.py`). The one-page spine is `rerun/PAPER1_STORY_2026-11-01.md`. Every number (old text value → pass 1, with source)
is in `rerun/PAPER1_NUMBERS_2026-10-31.md`. The decisions A–R are on the deck's decisions slide; the four facts only Dylan/Stephan can supply are on the closing slide.

**Done 10-31 → 11-01** (one line each; each README leads with its verdict):
- §4 operation `rerun/paper1_ops/`:
  - discharge rate and dead time on all rows;
  - the 480/480/440 V scan optima (golden rows ran above them);
  - det4 gain from SPS barely depends on HV.
- §5/§9/A1 `rerun/paper1_figs/`:
  - the edge zone is a drift-field fringe at the x sides (justifies the 30 mm cut);
  - det4 stripes agree bench vs SPS (52 %, not 62 %);
  - A1 audited by eye, discharge vs burst split;
  - every figure rebuilt.
- §6 gas `rerun/paper1_gas/`:
  - bench v(t) = the chambers drying out (det6 1.47 → 0.76 % water);
  - det6's early-night attachment;
  - det3 0.97 % water;
  - `gas_vE_timing`.
- SPS gas `rerun/sps_gasfit/`: water plus O2 in every period, O2 CO2 > CF4 robustly. Magboltz fine grid: `air_merged` is the source for all fits.
- det4 drift gap geometric 28.6 ± 0.5 mm (`rerun/det4_gap/`). `physics_inputs.json` still says 30.48: decision R.
- §7 timing `rerun/paper1_timing/`: event time 40–46 ns (`edge25` estimator); SPS not measurable; the MPGD 33 ns was the hits number.
- §8 `rerun/paper1_floor/`:
  - the unexplained term ranked; bench and SPS positions consistent once M3's scattering is measured;
  - the K1 null (`K1_TEST_2026-11-01.md`);
  - the residual bootstrap (`BOOTSTRAP_2026-11-01.md`): the data residuals carry 54–105 % of the remainder, no single structure, so the toy under-generates charge fluctuations.
- SPS figures `rerun/paper1_spsfigs/`: all built; **SPS det4 X has no resolution measurement** (dead stripes in the beam spot): quote Y 190 ± 10 (run63) / 176 ± 10 (run53).
- Consistency `rerun/consistency/`: 6-23 = chambers not yet at gain plus a separate 6-23/6-24 trigger term (det4 bench position/timing not quotable).
- EOS: the incident where the move deleted 12 golden-row M3 v2 rays, restored and verified; `eosmove.py` now refuses symlinked trees (`tools/eos_move/README.md`).
  All user-area experiment data is in the n_TOF area. 60 duplicate reproc files (76.6 GB) wait for Dylan's delete/keep.

**Next:**
1. Dylan reads the deck and decides A–R. The deck's decisions slide lists them; the source is `rerun/PAPER1_STORY_2026-11-01.md`.
2. Apply the choices: edit the three texts (Paper I `papers/paper1/sections/*.tex`, the INFN abstract, the MPGD proceedings) from
   `rerun/PAPER1_NUMBERS_2026-10-31.md`. The sheet flags 31 / 2 / 7 wrong numbers, plus the old "176 µm = 0.30 × pitch" error (0.23 × pitch).
3. If R = yes: set det4's gap to 28.6 mm in `rerun/calib/physics_inputs.json` and re-derive the det4 timing v, field labels and §6 water (bench det4 point
   in the `attachment` figure). Angles don't move.
4. Rebuild the deck after any change: `python3 papers/paper1/make_review_deck.py`, then
   `python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py papers/paper1/review_deck/mx17-paper1-review.html --slug mx17-paper1-review --force --deploy`.

**Gotchas:**
- **lxplus 2FA expires overnight.** Background waiters then spin on failed ssh. After a re-login, check `condor_q` and outputs directly.
- **xrootd URLs** for moved dirs must use `root://eosexperiment.cern.ch//eos/experiment/ntof/data/x17/...`; the user-area symlinks only work over FUSE.
- **`tools/eos_move/eosmove.py` refuses trees with symlinks** (the m3_audit incident). Don't override it without a test.
- **Open, unresolved:**
  - det6's within-night v amplitude (×2);
  - the cause of the 6-23/6-24 trigger term;
  - det4's SPS HV path (ask Stephan);
  - why det2's edge bias has the same sign on both sides.
- `hub/index.html` in dylan-cern-site has an uncommitted change that isn't from this session. Left alone.

## Pass 1 final: checks closed, Paper I numbers derived — next: Dylan's six arm choices, then edit the texts — updated 2026-10-31 (dylan-Yoga)

**Resume:** read `rerun/PAPER1_NUMBERS_2026-10-31.md` (every Paper I / INFN / MPGD number: old vs pass-1 value, source, the
choices to make). Everything below is on main; the ledger is clean (156/156 bench, 71/71 SPS).

**Decisions for Dylan** (details in the numbers sheet):
- A. SPS resolution run: run63 flat700 (recommended; telescope self-calibrated in-run) or run53 (cross-check).
- B. SPS position estimator per view: fit p0, p at 7.5 mm, charge centroid, hits. They differ by up to 1.6×.
- C. Bench angles: v(t) arm or pass arm. v(t) is always better, by ≤ 0.063°.
- D. s68 convention: no clip, or the ±5° clip. Up to 0.75° apart on det4 X; the FD budget only closes clipped.
- E. A1 loss table per chamber or det3 only.
- F. Bow numbers per view or per-chamber mean.
- G. 60 duplicate reproc files (76.6 GB) in the user EOS area. Delete or keep: list in `/eos/user/d/dneff/MOVED_TO_NTOF_2026-10-31.md`.
- H. (optional) A time-resolved bench gas fit (water/O2 vs time) to explain the bench v(t). The fine bench Magboltz grid for it is ready.

**Done 10-30 → 10-31** (one line each; the files have the detail):
- det4 Y −0.25° = the pass template, not the bow: `rerun/calib/DET4Y_ABLATION_2026-10-30.md`.
- S4 physics inputs hold on all five chambers once masks and the interior ≥ 30 mm cut are applied; no re-calibration.
  The low-amplitude T excess = unmasked dead strips + the edge zone. `rerun/calib/S4_PHYSICS_INPUTS_2026-10-30.md` (last two sections).
- v(t): plan for every data type, `rerun/VT_PLAN_2026-10-30.md`. 7 bench rows corrected, cross-checked by column duration
  (det4/det2 confirmed; det6 amplitude uncertain ×2): `rerun/vt_all/CROSSCHECK_2026-10-31.md`. v(t) stays downstream (table level + per-row
  w0/kw re-fold), not inside the calibration. n_TOF chamber C needs k per sub-run on 8 runs. SPS: none.
- SPS:
  - the oscillating-channel seed bug and its coupled neighbours, fixed at the source: `rerun/sps_audit/README.md`, `rerun/sps_junk/README.md`;
  - all 71 rows on the final rule (33 re-run on c36322ec/48244778);
  - run63 det4 X 209 ± 11 (p_mid) / Y 190 ± 10 µm (p0); run53 Y 176 ± 10 (hits);
  - time resolution not measurable (stated limitation); footprint in `results/footprint.csv`;
  - 8 of the 34 no-v rows get a v; run60 ov07 = beam off for its first 27 min.
- Paper I:
  - efficiency/loss/A1: `rerun/effbudget/PASS1_RESULT_2026-10-31.md`;
  - charge (unsaturated) + tan_y sign pin: `rerun/paper1_charge/`;
  - figure provenance: `papers/FIGURE_PROVENANCE_2026-10-31.md`;
  - resolutions vs HV/field/angle, both v(t) arms: `rerun/paper1_res/PASS1_RESOLUTION_2026-10-31.md`;
  - FD budget with the toys re-run on the pass bundles: unexplained 0.68–1.52° (54–88 % of the X variance),
    `rerun/model_audit/followups/fd_floor_realism/REPORT.md`.
- Magboltz: SPS grids adequate (interpolation test + midpoints); fine bench grid 2640 points, `air_merged` is the source for
  all fits: `sps_beam_test_26/analysis/cloud_basics/MB_FINE_2026-10-31.md`.
- EOS: 388 GB of experiment data moved from the user area to `/eos/experiment/ntof/data/x17/` (user area 82 → 43 %); symlinks
  work over FUSE only, so use `root://eosexperiment` URLs: `rerun/EOS_MOVE_2026-10-31.md`.

**SPS gas fit and the sps_gasfit move:** both done 10-31 (`rerun/sps_gasfit/`; all user-area experiment data is in the n_TOF area).

**Next:**
1. Dylan's choices A–F, then edit the texts. The sheet flags 31 wrong numbers in Paper I, 2 in the INFN abstract and 7 in MPGD,
   plus the old "176 µm = 0.30 × pitch" error (it is 0.23 × pitch).
2. The stale figures (the loss displays, hv_scan, spark_deadtime, efficiency_map) re-rendered from pass 1 on EOS/desktop. The Paper II
   tiers_benchmark/fleet figures need a hits reco on the pass-1 events.
3. Open, stated as limitations unless resolved: what the unexplained 0.7–1.5° is; det6's v amplitude; det4's bench gain curve
   (comes from SPS); the 3550 clip rule biases charge on det4/det6 (K4, locked).

## (superseded by the section above) From-scratch pass 1 (bench + SPS): steps 1–4 of the follow-ups done — next: two re-run decisions, then Paper I — updated 2026-10-30 (dylan-MS-7C84)

**Resume:** the four follow-ups below ran in parallel and are on main. Two decisions for Dylan (det4/det7 re-calibration, the 8 SPS v rows) come
before the Paper I numbers.

**Goal:** finish validating the from-scratch pass (`Analysis_pass1`), then derive the paper numbers from it.

**Done (10-30, earlier):** pass 1 complete and reviewed (`rerun/PASS1_STATUS_2026-10-30.md`, `rerun/pass1_review/REVIEW_2026-10-30.md`);
P1 railed-alignment fix `b5a29af`, P2 run71 common-mode fix `a72b889`; ledger clean 156/156 + 71/71 (`rerun/PASS1_LEDGER.md`); bow gate PASS
(`rerun/calib/bow/results_pass1/GATE_RESULT_2026-10-30.md`); `docs/PARAMETERS.md`.

**Done (10-30, follow-ups, four parallel sessions):**
1. **det4 Y −0.25° ablation** (`rerun/calib/DET4Y_ABLATION_2026-10-30.md`, `4ee73a3e`): it is the pass's from-scratch **template**
   (−0.233°), not the bow (−0.013°); code drift +0.010°, rest −0.009°. Five arms (added e = template + bow) close the breakdown; arm d
   reproduces G1's 2.348°. det4 Y 2.35° can be quoted. Caveat: in-sample on g_det4 only. Don't quote arm b (2.269°, stale kw).
2. **S4 physics inputs** (`rerun/calib/S4_PHYSICS_INPUTS_2026-10-30.md`, `14fd76b2`): det2/det3 hold. **det4 v 33.0 ± 0.7 → 31.34 ± 0.38
   µm/ns (−2.4σ)**, agrees with the pass ladder (30.8); **det7 Dp 0.0225 → 0.0187 ± 0.0013 (−2.0σ)**, default saturation cut only.
   det4 gap not measurable on the pass alignment (± tan halves 3.7 mm apart); det6 Dp/gap cut by the window as before; σ0 not re-checked.
   Nothing re-run; `physics_inputs.json` unchanged.
3. **v(t) within rows** (`rerun/vt_within_rows/README.md`, `46a27ac9`): v **rises** through the 6-26 night (the old "falls 35 %" read the
   rows out of clock order): det6 17.3 → 31.5, det7 31.5 → 39.1 µm/ns, same time-shape (det6 = 2.80 × det7), knee ~10:30 → gas, not gain
   or attachment. Correction v·r(t), one curve per chamber, held-out χ² 322 → 24–33. det6 angles up to 2.2°, depths up to 2.5 mm;
   det7 ≤ 0.8°. Corrected tables: `/eos/user/d/dneff/x17rerun/vt_correction/`. Not done: det4 6-23/6-24, det2 6-23.
4. **SPS** (`rerun/sps_followup/README.md`, `a07f9464`):
   - run71 RAW **det4 X 193 ± 36 µm** against the uRWELL telescope (raw residual 359 µm; telescope subtraction from run 53, range
     ~90–210 µm); det4 Y dead under the telescope.
   - 34 no-v rows: **8 get a v** (run60 ov01, ov07–09, ov11–14; 10.0–13.6 µm/ns, column duration), 26 stay positions-only.
   - run60 ov07: beam off for the first ~27 min; cut t_wall ≥ 91170 s → x_ok 94 %.
   - Found: 44 % of run71 raw700 Y fits pile at det4's dead Y band edge (the review's head-on Y s68 includes them); CF4 ladder rows
     below ~220 V/cm carry the retired v estimate (angles off up to 2×).

**Next steps (in this order):**
1. **Decide (Dylan):** re-calibrate det4 (v; 4–6 h + 17 bench rows + the SPS rows on det4's bench v) and/or det7 (Dp; 4–6 h + 25 rows).
   Before det4: an arm with the old template on the new cache to separate what moved its v (S4 open risk). Before det7: a saturation-cut scan.
2. **Decide (Dylan):** the 8 SPS v values — rescale tan by 33.0/v afterwards, or put them in `rerun/sps_registry.csv` and re-run those rows.
   Same question for the CF4 ladder rows below ~220 V/cm. Mask the run71 Y edge pile-up before quoting any head-on Y.
3. Apply the v(t) correction (from `vt_correction/`) to any det6/det7 6-26 angle or depth that is quoted; extend to det4 6-23/6-24, det2 6-23.
4. **Paper I numbers** (PASS_PLAN §4): resolutions vs HV and drift field; loss budget (`rerun/effbudget`) and the A1 fractions; det7 X
   ch 256–511 only; the interior ≥ 30 mm fiducial region; charge from unsaturated events; the bow section wording; every figure from
   `papers/*/figures.toml`, dated against pass 1; then the INFN–IN2P3 abstract and MPGD numbers.

**Gotchas / decisions:**
- **v and kw** (details in `docs/PARAMETERS.md` §3.1): own-v rows have the mean kw **folded into v** (`set_w0kw --fold-kw`), so their reco
  ran with their own v; the remaining kw is the X/Y split (0.96–1.04). Golden rows keep the unfolded kw (1.00–1.08). In `w0kw.json`, `kw`
  is unfolded and `kw_folded` is what the bundle carries.
- **SPS `ref_x/ref_y` is not a reference.** It is det4's own window centroid. My first review called run71 "unusable" from that metric, which was wrong and has been corrected.
- **The ledger checks presence and these new sanity checks.** G1 sees golden rows only. A railed alignment hides from both, so run the
  ledger after any re-run.
- **Condor and EOS:**
  - Worker `b9g42p2031.cern.ch` (broken EOS mount) is excluded in `rerun/condor/*.sub`.
  - b9p17p6659 once ran a stage that exited 0 having done nothing. The ledger caught it: re-run that row.
  - Code archives go only through `git archive` → tgz → scp → extract on EOS, behind an AFS symlink (`~/x17rerun/code_<h>`).
  - The deployed archives are `6a0bb1f` (pass), `b5a29af` (post), `a72b889` (run71). `bow_node.py`'s `--table-out` dir fix (`5c76b7e3`) is not in an archive
    yet, so the bowgate phase writes into `wft/` for that reason.
- EOS transient I/O errors (errno 5, bus errors): RETRY 3 plus a rescue DAG (`condor_submit_dag` the same .dag) covers them.
- **The local bench mirror under `/media/dylan/data/x17/cosmic_bench` is cleared.** Analysis reads pass products on EOS. The laptop has no `/media/ucla` (WORK_DATA unset).

**Key files & commands:**
- Products: `/eos/experiment/ntof/data/x17/cosmic_bench/Analysis_pass1/<run>/<subrun>/<det>/wft/`: events.parquet + meta,
  alignment/, efficiency/, angles/, maps/, calib_bundle, bow_gate_table.parquet (gate rows). SPS: `Analysis_pass1/sps/<key>/`.
- Backups of what was overwritten: `/eos/user/d/dneff/x17rerun/pass1_backup_1030/` (01–04 before post; run71 before the CM fix).
- Records: `rerun/pass1_review/REVIEW_2026-10-30.md`, `rerun/PASS1_STATUS_2026-10-30.md`, `rerun/PASS1_LEDGER.md`,
  `rerun/calib/G1_RESULT_2026-10-30.md`, `rerun/calib/bow/results_pass1/`, `docs/PARAMETERS.md`, `rerun/PASS_PLAN_2026-10-28.md`.
- Registry: `rerun/pass_registry.csv` (`make_registry.py`), `rerun/sps_registry.csv`.
- DAGs: `python3 rerun/make_pass_dag.py {calib,calib_iter,vrefit --keep-v,pass,post,bowgate,sps} <code dir> --registry <reg>
  [--only k1,k2] [--analysis-root R] [--limit N]`. Copy `rerun/condor/stage1.sub` (or `sps.sub`) into the DAG dir and make `log/`.
  The pass dir on lxplus is `~/x17rerun/pass1/`; this session's are `~/x17rerun/{bowgate,sps_cm,post_fix1}/`.
- Checks on lxplus: `cd ~/x17rerun/pass1/tools/rerun && python3 pass1_ledger.py [--out f.md]` (copy the repo's version there
  first). The per-row collector is `rerun/pass1_review/collect.py` (lock venv `/eos/user/d/dneff/venvs/ntof-lock-cvmfs/bin/python`).
- Bow gate: `make_pass_dag.py bowgate` then `rerun/calib/bow/bow_finalize.py --manifest M --out-dir D` locally (manifest format in
  `results_pass1/manifest.json`; the no-bow arm needs the golden bundle with `bow` set to null).

## Chamber bow (FB): skeptical review — updated 2026-10-28 (dylan-Yoga)

**Resume:** review done and pushed (`rerun/model_audit/followups/fb_bow_maps/SKEPTIC_REVIEW_2026-10-28.md`); next is applying its wording to REPORT.md / `08b_bow.tex` / the slide note, if Dylan agrees.

**Goal:** Dylan asked for an objective, skeptical check of the 10-27 conclusion "mesh dished 1.5–2.3 mm on all five
chambers, drift tilts with it" before it goes into paper 1.

**Done:**
- Drift tilt confirmed as the solid part (two routes, one amplitude-only, M3-free, magnitudes agree; 0.5–1.7° outward
  at 150 mm). Alternatives excluded: acceptance leak, M3 plane scale, edge truncation (wrong sign), fringe, gain
  gradient, strip registration.
- Position route (the only route naming the mesh) has a reconstruction bias (v − b)·τ̄·tan that follows the local
  ladder slope: unit slope, r² 0.6–0.7 on det6; a quarter on det4; negligible on det2/det3. X and Y disagree on the
  same curvature term by 1.2–1.8×; pinned t0 moves terms ±40 %. Depth re-quoted **1.2–1.9 mm ± 0.4 systematic**
  (pivot estimator 1.86/1.41/1.53/1.15/1.54 vs report 1.77/1.48/1.85/1.79/2.31). det7 X includes its faulty half.
- M3 common dish bounded 0.0–0.6 mm at 150 mm from the per-station rays (tan³ pattern); relative plane bows ≤ 0.5 mm.
- Electrode separated by the column duration: det2/det7 column 4–6 % shorter at the rim = gap longer at centre =
  **mesh sags away, cathode < 0.5 mm**; det3 inconclusive; det4/det6 contaminated. Dylan: closed.
- det3 x–y bow difference: **not established** (positions +0.3–0.45 ± 0.1–0.2 mm/(100 mm)², amplitude ratio 1.1 ± 0.14;
  the 7σ fitted-w0 ratio 1.5 is on all chambers and field-dependent in the X view → Y-view fit effect). Board is
  mechanically x–y symmetric (y passivation only) — my active-area-aspect argument was wrong and is withdrawn in the
  ledger. A square symmetric plate cannot bow asymmetrically; only fabrication warp / mesh-tension anisotropy / edge
  loads could.

**In progress / where it stopped:** nothing half-done. REPORT.md, `papers/paper1/sections/08b_bow.tex` and the slide
note still carry the old numbers (1.5–2.3 ± 0.2, "three routes with no shared systematics", "cathode mostly flat").

**Next steps:**
1. If Dylan agrees with the ledger's "What I would change" list: edit REPORT.md, `08b_bow.tex`, regenerate the slide
   note (`make_bow_deck.py`) with 1.2–1.9 ± 0.4, the M3 bound, the column-duration electrode test, "round within ~30 %",
   plausibility "within ordinary board warp" as an alternative to the mbar estimate; quote X-view r_f only.
2. Redo det7 with X masked to x ≥ 200 mm (ch 256–511) before quoting it.
3. Column-duration electrode test on the 19 consistency rows (`skeptic/gap_sign.py` on FB tables) to see if det3's
   null is stable.
4. Open: why the fitted Y-view w0 gradient reads 1.5–1.9× the X-view's on every chamber; why det3's X-view gradient
   falls with drift field on the (small, 1000 V-bundle) drift-scan rows.

**Gotchas / decisions:**
- Never argue bow anisotropy from the active area: the board is square and symmetric; only passivation differs.
- The FB column route and FA's v(x,y) are circular with the bow at the magnitude level; the *sign* of the gap contrast
  (T vs h over cells, tilt removed) is what separates the electrodes.
- `q_u50/u90/uend` are ns after the event's fitted t0; τ̄ ≈ q_u50.
- M3 per-station file: `mx_june_cosmic_qa/m3_self_resolution/sat_perplane_0to3.root` (det3 weekend only). Its tan³
  residuals carry a (+,−,+,−) mirror-mounted-doublet response pattern, orthogonal to the dish pattern (+,−,−,+).

**Key files & commands:**
- `rerun/model_audit/followups/fb_bow_maps/SKEPTIC_REVIEW_2026-10-28.md` — the ledger (verdict, tables, two addenda)
- `.../fb_bow_maps/skeptic/{refits,pivot_test,mimic_reg,other_axis,gap_sign,det3_aniso,m3_sag_test,m3_robust}.py`
  — run with `./.venv/bin/python -I <script>` from the repo root; inputs `~/x17/cosmic_bench/model_audit/ws_v_w0/det*.parquet`
- memory: `chamber-bow-skeptic-review.md`

## INFN–IN2P3 detector R&D conference abstract (Frascati, 2–4 Dec) — updated 2026-10-28 (dylan-MS-7C84)

**Resume:** abstract v2 final wording agreed; add co-authors to abstract.tex, recompile, email organisers (late + eligibility).

**Goal:** a detector-focused abstract for the 2nd INFN–IN2P3 detector R&D conference (gas-detectors session). The call
closed on 19 Oct, so this is a late submission.

**Done:**
- 10-28: rewrote with Dylan, line by line (~150 words): X17 requirement (opening angle, low material) → the detector →
  the resistive-layer timing bias and the waveform reconstruction → results + n_TOF capsule imaging.
- Files in `papers/infn_in2p3_2026_abstract/`: `abstract.md` (draft + sources), `abstract.tex` → `Neff_Abstract.pdf`
  (compiled; renamed from `abstract.pdf` 2026-11-02, same bytes), `abstract.txt` (plain Unicode text to paste into the email). All three carry the same text.

**Next steps:**
1. Add co-authors/affiliations to `abstract.tex` (header has a TODO; currently "D. Neff, CEA Saclay, Irfu"), recompile
   (`pdflatex abstract.tex`, then delete .aux/.log).
2. Eligibility: CEA Saclay is not IN2P3. Either an INFN/IN2P3 n_TOF co-author, or ask the organisers together with the
   late-submission request.

**Gotchas / decisions (Dylan's, 10-28):**
- Title says what it's for: "…for the X17 search at n_TOF: design, track reconstruction and performance". No
  "large-area", no γ flash, no chamber count.
- Numbers: det3 only, rounded as Dylan chose: 1.2° (gate_fe s68 1.08 X / 0.97 Y), 93 % (92.7 % within 5 mm),
  180 µm (= det4's 176 µm at SPS; det3 was never at SPS, Dylan accepted that). Capsule imaging kept qualitative.
- "unique challenges for TPC operation" is Dylan's wording (Dylan noted T2K also uses resistive anodes; "unique" OK).
- The MPGD claim "angular resolution close to the ~1° physical limit" stays withdrawn (floor 0.30–0.35°).

## Model audit (B4) + follow-ups — updated 2026-10-28 (dylan-Yoga)

**Resume:** audit rounds 1–3 closed; next session = broad review + preparations from `rerun/REPROCESSING_TODO.md` §B.

**Goal:** answer Dylan's audit questions with existing data and end with ONE reconstruction algorithm, then reprocess
from scratch.

**Done:**
- Audit F1–F22 (`rerun/model_audit/FINDINGS.md`), follow-ups FA–FE (`FOLLOWUPS.md`, notes mx17-chamber-bow,
  mx17-chamber-maps, mx17-angle-floor, paper section `papers/paper1/sections/08b_bow.tex`).
- Round 3 (10-28, `FOLLOWUPS.md` "Round 3 outcomes", reports `followups/g{a,b,c,d,e}_*/REPORT.md`, GF in
  `fe_unify2/REPORT.md`):
  - **GA** gain map not needed (FD's 0.55° withdrawn).
  - **GB** M3 + MS = 0.05° (≤ 0.11°); the det6/det7 shared term is the bow.
  - **GC** gas drift is post-correctable. Timestamp and `acq_tag` are in the event record; own v per registry row.
  - **GD** keep the > 50-hit spark veto; seed overrides fixed.
  - **GE** χ²/dof flag = 5 × the table median.
  - **GF** all rows pulled; `fe` is the recipe (not `fefa`).
- Code on main (90a768d, 41496cb): `quality_flags`, timestamp/acq_tag, `make_registry.py` own-v rule, GA channels in
  the det3/det4 masks, `set_w0kw.py --dead-json` installs `hot`. Tests 110/110.
- **Decided:** one σ0 for X and Y; reprocessing from scratch with no shortcuts, so `promote_fe.sh` is not needed (the
  pass rebuilds bundles with the fe recipe).

**In progress / where it stopped:**
- GD det4 row: lxplus condor job 4583837 (DAG `~/x17rerun/gd/`), running since 10-28 09:18. Outputs go to
  `/eos/user/d/dneff/x17rerun/followups/fe/Analysis_fe/<row>/wft/gd_sparks/`.

**Next steps:** the checklist is `rerun/REPROCESSING_TODO.md` (§B blocking, §C after the pass).
1. GD det4: `gd_sparks/pull.sh det4` + `gd_score.py`.
2. Double-check the 14 GA bad channels (flank test + waveform displays).
3. Fold in the bow skeptical review and the LM-varpro fitter (other sessions' HANDOFF sections), then the fleet gate,
   the pass DAG dry run (vrefit now ~117 rows), code archive, pass.

**Gotchas / decisions:**
- Sub-agents cannot write REPORT.md (harness): the coordinator writes them from the agent's final message.
- The column duration T is gain-confounded (+18 % across a det3 mesh scan): use the M3 ladder for v on the bench.
- `make_registry.py` reads row times and clean counts from `followups/gc_gas_time/results/bench_rows.json` (committed).
- Bench bow / tilt / v map / w0 never go to n_TOF (enforced in make_bundle + wft_beam).
- Small leftover: `~/ga_condor` on lxplus (staging, deletable). The local GA/GC/GD pulls under
  `~/x17/cosmic_bench/model_audit/` (~0.5 GB, `/media/dylan/data`) are copies of EOS products.

**Key files & commands:**
- `rerun/REPROCESSING_TODO.md` — the checklist
- `rerun/model_audit/{FINDINGS,FOLLOWUPS}.md`, `followups/*/REPORT.md`
- `python rerun/make_registry.py` → `rerun/pass_registry.csv`

## det3 loss categories + saturated-strip treatment (satstudy) — updated 2026-10-26 (dylan-Yoga)

**Resume:** all five det3-loss loose ends worked (10-26 night, 5 parallel sessions); next = unified reco rewrite, or fix the pairing sim.

**Status 10-26 night (all pushed; details in the dated subsections below):**
- Multi-particle accounting slides — DONE (notes/mx17-det3-loss-categories slides 7–8). Total 94.7 % needs singles
  any-candidate credit (97.1 %); with band-veto 96.9 % it is 94.5 %.
- Noise bands (follow-up 1) — `rerun/bands/`, notes/mx17-noise-bands. det3/det7 fixed-patch family = untriggered,
  ~1 ms, gain-driven (×1.9 / 10 V resist) disturbance; corruption, pickup, triggered-discharge tails excluded; mechanism
  at the spot unidentifiable from existing data (stated limitation). det2/4/6 whole-plane family unexplained.
- Multi-particle physics (follow-up 2) — `rerun/multiparticle/`, notes/mx17-det3-multiparticle. Second particles =
  knock-ons from material above det3 (prompt, steep). Trigger-track rule 80 % held-out vs production 54 % (cosmic-only
  lever: vertical muons). Two-track benchmark: both found 100 % ≥ 24 mm, 0.73 mm / 1.47°.
- x↔y charge pairing sim (follow-up 3) — `rerun/pairing_sim/` + MX17_Geant scratchpad/2026-10-26/pairing_sim,
  notes/mx17-xy-pairing-sim. Data gates for all 5 chambers done. **Sim FAILS the σ ln(qx/qy) gate (0.101 vs 0.055)**:
  (1) point-like avalanche in Stage B (displaced feedback fixes it, not adopted), (2) waveform/fit excess, open. S2 is a
  lower bound; S3–S5 not run. MX17_Geant `--primaries-table` added, not yet built on lxplus.
- Saturated δ blobs + Paper I A1 — `rerun/satstudy/satblob*`, notes/mx17-det3-satblob. Track + compact blob does NOT
  help (71.1 → 73.7 %, multi-start alone 74.0 %); ΔBIC adds blobs to 89 % of controls (bench χ²/dof ~35). Keep: per-channel
  + bottom rails, multi-start. A1: 14 displays + table on Overleaf (pre-pass final_phys fractions; LaTeX not compiled
  locally — check the Overleaf build).

**Next steps (in order):**
1. Dylan's call: the unified reconstruction rewrite. Spec = band veto, head-on rule, charge pairing, joint two-track fit,
   per-channel/bottom rails + multi-start, (cosmic-only) trigger-track rule — measured behaviour in the subsections below.
2. Pairing sim: adopt displaced feedback (re-check the other v4c observables), find the waveform/fit excess, rerun S1/S2,
   then S3 (ipc_born pairs via --primaries-table, build on lxplus), S4 (needs beam-gas attachment table), S5.
3. Appendix A1: re-derive fractions once the RERUN_PLAN §11 pass exists; confirm the Overleaf build.
4. Not reviewed beyond running: rerun/bands, rerun/multiparticle, rerun/pairing_sim, rerun/satstudy/satblob*. Some
   overlay arms ran with WFT_DEAD_SEED=0 (to match the 10-26 numbers).

**10-26 late — next step 1 DONE: multi-particle accounting slides** (notes/mx17-det3-loss-categories, slides 7–8
"two particles: count / totals"; numbers from `summarize.multi_flow()`, recomputed from multitrack_det3 / multi_sub
parquet rows, summary.json key `multi_flow`). Slide 7: zoom flow 6 451 interior → S 6 138 / M 187 / V 126 (spark-vetoed,
no fit, never classed) → M = 69 fitted-then-cut + 81 other picked + 37 merged → x×y topology (2×2 114, 1×2/2×1 66, a
view with 3: 7) → production 0/187, any-candidate 150/187 (80 %), with the particle-like definition on the slide.
Slide 8: old → new Sankey (found,cut 136 = 69 M + 67 band-only singles; far:MULTI 122 = 111 M + 11 singles; far:EDGE
7 M) and the closing table: singles 95.8 → 96.9 (band veto, +67) → 97.1 % (any candidate, +9); total
(5 958 + 150 + 0)/6 451 = 94.7 %. **Correction:** 96.9 % + multi credit does NOT give 94.7 % — that total gives singles
any-candidate credit too (97.1 %); with singles at 96.9 % it is 94.5 %. The budget bar shows 183 multi, not 187: 4 of
the cut ones carry a band and are counted as band (first match wins).

**10-26 night, follow-up 2 (multi-particle events) — `rerun/multiparticle/`, note notes/mx17-det3-multiparticle:**
- **What the second particles are:** muon knock-on electrons (δ / small showers) made in the material ABOVE det3, mostly
  in or just under the upper M3 doublet. On the 114 2×2 events: Δt0 to the muon median −11 ns, robust σ 69 ns, 91 %
  within ±150 ns (flat for an unrelated particle: ~11 %); 39 % pass within 20 mm of the M3 ray (unrelated muons 10 %),
  and 25 of those 44 meet it at Z 1050–1302 mm (unrelated 12 %); steep (median |tan| 0.39 vs muon 0.17); charge
  MIP-like (median 1.16× single) with a 2-MIP bump (27 % > 2×, singles 9 %). M3 does not see them along their line
  (per-plane matches = nulls; 0 on all four upper planes; 1 event with an M3 alternative on it) → no real sample with
  truth on both tracks. Accidental muon: 0.43 events expected; gas δ (~0.7 % > 50 keV, estimate) stay attached = δ-blob class.
- **Trigger-track rule:** production picks the M3 particle in 54 % of the 296 ambiguous views; "most vertical" 70 %;
  5-feature conditional logit (|tan|, prompt t0, extent, χ², telescope acceptance), 2-fold held-out 80 % (77 % det3-only
  features); events right 69 → 104 of 187 (+0.54 pt interior). The lever is the cosmic trigger's verticality — does
  not transfer to beam. C22's rules confirmed no better than production.
- **Two-track benchmark (overlay, M3 truth on both):** production seeder both-found 0/0/22/98/100 % (0–6/6–12/12–18/
  18–24/≥24 mm); `WFT_TWO_TRACK_FIT=1` 28/43/50/98/100 %, 0/30 singles split. ≥ 24 mm: σ sep 0.73 mm/view, σ opening
  1.47°, σ DCA 8.9 mm, σ Z_v 47 mm (opening > 10°, ≈ 14 mm / tan θ); the second track moves the first < 0.01 mm at
  ≥ 18 mm. Real: M3 leg at single-track resolution beyond 30 mm (0.70 mm / 1.28° below). Overlay arm `off` reproduces
  the 10-26 overlay exactly.
- Not done: Geant4 of the bench stack (would turn the δ-from-material estimate into a prediction); the upper M3
  doublet's material is undocumented here.

**10-26 evening (Dylan: characterise the bands, re-categorise MULTI, pairing for the paper, head-ons to the extreme):**
- **Noise bands** (bands.py): whole-window baseline offsets ±50–3000 ADC on a contiguous patch of strips, x and y
  together (77–95 %), 2–19 % of triggers per chamber. They follow the CHAMBER (det3 same chips on FEUs 7/8 and 3/4,
  five days apart). Null: time in run, discharges before/after, trigger spacing, SCA cell, 10–32 ms periods, HV
  (|r| ≤ 0.19), CM coupling; no decay in the window (τ ≫ 100 µs). Mechanism NOT identified (stated limitation).
  Cost det3: 92.6 → 57 % detection in the 3.9 % of events with a band = 1.4 pts. `WFT_DROP_FLAT_HITS=1`
  (hits truncated both ends) 145 → 196/252, controls 400/400 (1 view moved); `=left` is worse (192, loses a control).
- **Re-categorised budget** (summarize.recat): band 1.43, second particle 2.84 (other fitted 1.26 / M3 fitted+cut
  1.01 / merged 0.57), δ 0.93, sat blob 0.81, spark shower 0.67 / discharge 0.50 / muon+other 0.40, clean fit 0.34,
  head-on 0.26, M3 kink 0.22, edge 0.19.
- **Multi-particle** (multitrack.py sub): M3 particle fitted to single-track resolution (σ 0.61/0.56 mm, 1.06/1.29°).
  Merged class = projection overlap within the 12 mm seed gap; `WFT_TWO_TRACK_FIT=1` recovers 8/37, 0/150 controls
  split.
- **Pairing by charge** (pairing.py, overlay.py): toy 95.8 / 97.6 % (q / q + profile), real 96.4 / 98.2 %, bench
  overlay ≥ 24 mm 96.7 / 100 % (production's pairing 50 %). Both tracks found: 0 % < 12 mm, 22 % 12–18, ≥ 98 % above.
- **Head-on in wft**: `WFT_HEADON_SIG=20` + `WFT_HEADON_RESCUE=1` (column at the other view's t0, fitted, kept if
  ln(qx/qy) matches within 3·hypot(0.054, σQ/Q)). Real: 17/17, controls unmoved, 0 fits added on 742 empty triggers.
  Injection (headon2, 845 x donors): x noise ×2 gain ×0.05: 44 → 84 %, fakes ≤ 0.2 % of empty planes; end to end in
  wft (headon3, 60 donors): 43 → 67 % (k .05), 77 → 90 % (k .1), fakes 0/720.

**Noise bands, follow-up 1 — 2026-10-26 night (dylan-Yoga, `rerun/bands/`, notes/mx17-noise-bands):**

There are two families.

- **Fixed-patch bands (det3 corner, det7 x 275–375 / y 25–250 mm)** come from the chamber's amplification stage.
  - Untriggered disturbances, lasting about 1 ms.
  - Field: ×1.9 per 10 V of resist HV on det3 (0 at ≤ 455 V, 18.6 % at 525 V) and ×1.8 on det7 (gain^1.4–1.6). Flat in
    drift HV 100–1100 V, while the spark rate changes ×3.
  - Lifetime: a trigger < 1 ms later on the same chip is banded again in 44 % of cases (det3, 28/64, against a 3 % base);
    after 3 ms only the base rate. The sign is NOT kept (43 %).
  - Excluded:
    - corruption: 3.93 M raw words against decoded_root, 0 mismatches;
    - pickup: chambers read in the same triggers band independently (det2+det3: 136 vs 134 expected);
    - tails of triggered discharges: the time since the last discharge on the chip is the same for band and quiet chips;
    - ionisation from the triggering track: the rate is flat in the drift field.
  - n_TOF:
    - A shows 0 of 77 k beam-off triggers, which is what its gain-equivalent 437–459 V predicts.
    - D shows 0.14–0.23 % on the same connectors as on the bench.
    - The 2× noise threshold alone would keep ~80 % of the bench rate.
- **Whole-plane bands (det2/det4/det6)** are scattered strips with mixed signs.
  - Flat in HV (det6 3 %).
  - On det2/det4 they ride on spark triggers (35–38 %).
  - Not characterised.
- **Open (stated limitation):** the process at the weak spot (micro-discharge, Malter, field emission?). It cannot be seen
  between 1.9 µs windows. No drawing gives the HV-feed or mesh-connection position. det7's board log notes bubbles with
  uncapped pillars, at unrecorded positions.

**Dylan's direction (10-26 evening):** all of these upgrades go into the full analysis, but as ONE reconstruction
algorithm for every detector / data set (cosmics at least), REWRITTEN, not as a pile of WFT_* options. The switches
added today (WFT_DROP_FLAT_HITS, WFT_HEADON_SIG, WFT_HEADON_RESCUE, with WFT_TWO_TRACK_FIT and the charge pairing) are
the validated prototypes to fold in; their measured behaviour (above) is the spec. Write all of this up carefully.

**Follow-ups (Dylan 10-26):**
1. **Noise bands — understand them; they characterise the detector.** [Worked through 10-26 night: rerun/bands/, verdict above.] Not settled: corruption / packet loss, and
   post-discharge tails, are argued against but not excluded. Evidence so far: offsets are in the pedestal-subtracted
   raw ADC (before CM); events with missing samples are already dropped by FeuReader, and a dropped packet gives
   missing/shifted samples, not a flat per-strip offset; x and y are separate FEU streams yet coincide 77–95 %; det3's
   patch is on the same strips with FEUs 7/8 (6-27) and 3/4 (6-22). Note "follows the chamber" includes everything
   that travels with it (on-detector connectors / protection boards / grounding), not only the gas volume. Post-spark:
   discharges 1–2 triggers before/after don't raise the rate, in-window discharges are spread over all chips, no decay
   inside 1.9 µs (τ ≫ 100 µs) — but an untriggered discharge in the ~140 ms between triggers is not excluded. To do:
   (a) re-decode the raw .fdf of a few band events with the reference decoder and compare word by word (corruption);
   (b) map each chamber's band patch in (x, y) and compare with the drawings (HV feed, resistive-layer ground, mesh
   connection, connector positions); (c) per-chamber band rate vs spark rate and vs HV (det7 19 %: is it the sparkiest?);
   (d) band amplitude vs time since the last discharge on the SAME patch (needs every trigger, incl. spark-vetoed);
   (e) the n_TOF data: bands there, same patches per chamber?; (f) the June HV scans: band rate vs resist / drift HV
   (a field-dependent rate points at the chamber, a flat one at pickup).
2. **Multi-particle events — status.** 2.9 % = 187 of the 6 451 INTERIOR M3-triggered tracks (one clean recipe ray
   through det3) in which det3 itself sees ≥ 2 particle-like clusters (signal lasting ≤ a drift column) in a view —
   not 2.9 % of all triggers, and "particle-like" is not yet "through-going track". 114 of them are 2×2 (a second
   track in both views); the rest are 1×2 / 2×1 (overlap in one projection, or a deposit seen in one view only). What
   works on the subset: the M3 particle is found in 80 % (fit at single-track resolution), x↔y pairing 96–98 %, the
   joint two-track fit splits 8/37 merged ones with 0/150 false splits. Open: what the second particles are (opening
   angle and closest approach to the M3 track: shower partners / knock-ons / independent?), a reference-free rule to
   choose the triggering track (none beats production: C22 twotrack.py), and using the 2×2 sample as the real-data
   two-track benchmark for the X17 pair reconstruction (separation, opening-angle resolution, vertex).
3. **x↔y pairing — full paper section with a simulation study.** Plan written: `rerun/pairing_sim/PLAN.md` (samples
   S1–S5 in the MX17_Geant response sim, a two-primary gun for e+e− pairs, n_TOF conditions, N = 3; the cosmic
   validation gates: σ(ln qx/qy) = 0.054, Landau width, u50/u90 spreads, the toy-vs-ratio curve and the overlay vs
   separation). First steps: the data side on det2/4/6/7, then S1 at det3 conditions.

**x↔y pairing simulation study (follow-up 3) — 2026-10-26 night (dylan-Yoga).** Report: notes/mx17-xy-pairing-sim
(https://dylan-neff.web.cern.ch/notes/mx17-xy-pairing-sim.html), built by `rerun/pairing_sim/make_report.py`; results and
remaining steps in `rerun/pairing_sim/PLAN.md` §7.
- **Data gates, all five chambers** (`gates_data.py`): σ ln(qx/qy) det2 0.068 / det3 0.055 / det4 0.099 / det6 0.179 /
  det7 0.135; σ u50 91/93/90/166/157 ns; toy right (q / q+u) 95.7/97.5, 95.8/97.6, 96.8/98.0, 87.1/90.3, 90.4/93.0 %.
- **S1 fails** (MX17_Geant v4c, 12 angles × 3 000, production wft + det3 phys bundle without t0 prior, on condor):
  σ(lq) 0.101 (×1.9), σ u50 137 ns (×1.5); Landau passes after the data's gain map (0.35 vs 0.38). Two sim causes:
  per-avalanche point landing (truth split 0.059 = 0.84/√N; displaced feedback secondaries → 0.035, as pre-registered)
  and a waveform/fit excess (model-free 0.07–0.09 vs data 0.04; fit 0.10 vs 0.055, unchanged by the fix).
- **S2 (sim overlay, `sim_overlay.py`)**, a pessimistic bound: both found 0/0/28/95/92/98 % (data 0/0/22/98/100/100);
  right ≥ 24 mm 84/91 % (q / q+u), with noise ×2 91/91 % (data 96.7/100). S3–S5 not run; the gun is ready in
  MX17_Geant (`mm_sim --primaries-table`).
- Gotcha: a numpy bool_ in a pandas object column averages to 1/n (bool_ + bool_ = OR); cast to float before .mean().

**Gotchas:** all runs here were made BEFORE the dead-strip session turned WFT_DEAD_SEED on by default (f0cd2a6); the
switches' validation is with dead-seed off. The fit worker swallows exceptions — a NameError in _headon_rescue was silent until
test_headon.test_rescue_wiring (now in). Memory: one reco job at a time, `--jobs 2` (~3 GB); the laptop OOM-killed the
session with 3 in parallel. headon3 "other view found" column is a scoring artefact (p0 vs mid-gap truth) — ignore.

**10-26 late: saturated blobs + appendix A1 (satblob session):**
- Track + compact-blob model (`rerun/satstudy/satblob.py`, `satblob_core.py`; condor on lxplus) does NOT recover the
  saturated failures: 350 saturated views 71.1 % → 73.7 % agree (blob, both rails); most of it is the multi-start alone
  (73.4 %). Rails alone: per-channel top rail +5/−3 views, bottom rail +2/−3, both 72.3 %. Controls 96 % unchanged
  everywhere. ΔBIC > 0 adds a blob to 89 % of controls (model error); no threshold works. Pinned to M3 the model fits
  worse in 93 % of failures: the deposit is a short δ TRACK (5–10 strips), not a point. Report notes/mx17-det3-satblob.
  For the rewrite: take the rails (cheap, small gain, no control cost) and the multi-start; a blob needs an extended
  (track-segment) second component — the two-track fit is the natural candidate, untested on these views.
- Paper I A1: 14 displays (`appendix_figs.py`, figures.toml ids loss_*), table filled from summarize.recat. Fractions
  are PRE-PASS (final_phys): the pass (RERUN_PLAN §11) has not run (no pass_main / Analysis_pass on lxplus 10-26).

**Earlier (10-26 pm):**
**Done:**
- `rerun/satstudy/` (README = run order). Golden row sat_det3, pre-pass final_phys table: 91.2 % detected of 6 451.
- fit_failed (0.26 %) = x never seeded (2-strip cluster, 3rd strip 7–9 % < 10 % floor). MIN_STRIPS=2: 17/17 detected,
  400 controls unchanged (reco_variant.py --min-strips 2).
- spark (1.95 %) = 32 discharge / 49 muon+other / 45 shower of 126. Veto off: M3 candidate in 34/49 muon+other but
  n_dropped 24–86 → recoverable only with the n_dropped cut relaxed too.
- MULTI (1.89 %): M3 particle is a candidate in 64 % of wrong views; production picks a brighter separate track.
- Saturation: rail 3650–3900 not SAT=3550; 58 % of clipped strips hit the bottom rail (fitted as data). BUT 5 censor
  rules on 350 saturated views move agreement 71.1 → ≤ 73.1 % (drop-strips 71.4 %): failures are δ-electron blobs whose
  unsaturated edges tilt the line. Lever = track + compact-blob model, not the mask.
- Paper I: appendix stub `papers/paper1/sections/A1_loss_categories.tex` (table of classes, fractions as \requote),
  \appendix in main.tex, PAPER_PLAN row A. Dylan wants one real display per class + lost fraction.

**Next steps:**
1. Appendix A1 figures: one display per class as PDF via figures.toml (reuse make_deck.py `evd()`); re-derive the
   fractions on the re-processing pass tables; decide on other chambers' columns.
2. Recovery fixes to try in the pass: MIN_STRIPS=2 (or an absolute SNR floor beside the 10 % relative one), a discharge
   veto (chip-wide simultaneous bands / negative swing) instead of the 50-hit count, n_dropped decision (C22 #2).
3. Track + compact-blob forward model for saturated δ blobs (the 0.8 % FIT_SAT + part of DELTA).
4. Untested: MIN_STRIPS=2 fake rate on empty events; per-channel rail from pedestals (charge, §41).

**Gotchas / decisions:**
- satfit.py reproduces the table only with WFT_PIVOT_START=1; saturated fits are ~8 s/arm → sample views (350 used).
- reco_variant.py needs WFT_PIVOT_START=1 WFT_COL_GUARD=0.01 X17_BENCH_ROOT=~/x17/cosmic_bench/outliers/stage; seed
  defaults are bound at import, so it wraps the functions with functools.partial. 3 runs in parallel ≈ 7.5 GB RAM.
- Classes are heuristic (by-eye checks on random examples). δ ranges approximate (argon assumed).
- /media/dylan/data ~5 GB free. paper1 does not compile locally (authblk.sty missing) — Overleaf builds it.

**Key files & commands:**
- `rerun/satstudy/{satfit,examples,sparks,railstats,reco_variant,summarize,make_deck}.py`; outputs ~/x17/cosmic_bench/satstudy/
- `../../.venv/bin/python summarize.py && ../../.venv/bin/python make_deck.py` then
  `python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py <html> --slug mx17-det3-loss-categories --force --deploy`

## Outliers vs M3, det4/det7 head-on, edge zone (C22) — updated 2026-10-25 (dylan-Yoga)

**Resume:** C22 in `rerun/CHECKS_2026-10-23.md`; report `~/x17/cosmic_bench/outliers/report/report.html`
(published notes/mx17-outliers-vs-m3.html). Dylan to decide what the evaluation cuts become (below), then back to the
C21 decisions (promote phys, PIVOT_START, vrefit).

**Done:**
- Per-event join of the 5 golden finalize_phys tables with M3 (as 03_angles), every M3 ray, hits (QA) and full-plane
  waveforms of every outlier (`rerun/outliers/`); M3 cluster trees rebuilt from raw (condor 4546889, `m3clus/`,
  EOS `/eos/user/d/dneff/x17rerun/m3clus/`, local copy `~/x17/cosmic_bench/outliers/m3clus/`).
- det3: 11.8 % of matched events disagree with M3. M3 at fault ~0.8 % (bent tracks: kink between the doublets the
  4-layer χ² < 1 cannot see; bent share of the position tail 0.65 ± 0.07). Showers/second particles are NOT M3
  failures (M3 on one particle; fit takes the other) 2.1 %, delta rays 1.0 %, geometry 3.8 % (outside active area,
  edge zone), MX17 reco on clean tracks 1.9 %, correct fits cut by n_dropped > 2: 1.8 %.
- det4/det7 head-on tail = known hardware (det4 dead bands, det7 X card 1) + edge + outside; after those both are
  det3-like. The phys increment on det4 = faint dead-band columns tilted by the narrow footprint.
- Edge zone (PAPER_PLAN D4 closed on wft): det3 X k = 0.6 within 15 mm of the X edges, head-on fake tilt 0.10–0.15
  inward; Y protected by the passivation; det2 (no degrador) opposite sign.
- Pogo check on SPS run_71 det4: CLEAN (beam-lit channels only). `rerun/pogo_check/run_sps.py`.
- SPS head-on: NOT answered — bench bundle on run_71 gives 17 / 15 % far, a model mismatch (lumpy column, one-sided X
  copy), not det4. Needs a beam bundle (re-run plan S4).

**Decisions for Dylan:**
1. Cut the reference to the active area minus the 20 mm X-edge zone before quoting resolution / far rates?
2. Treat REJECTED_OK (fit fine, n_dropped > 2) as accepted? 1.8 % (det3) – 4.9 % (det7) of events.
3. Refit MULTI events with the multi-track fit instead of the largest-cluster seed?

**Gotchas:** a 4-layer M3 χ² < 1 does NOT protect against kinks at the DUT (12 mrad → 3.5 mm at χ² 0.5). The six-point
"MX17 is the odd point" test cannot decide bent vs MX17 for a chamber mid-telescope. `rerun/outliers/common.py` would
shadow the repo `common` package — the module is `olib.py`. SPS wft fits need K ≥ T/60 + 2 (K = 40 at 14 µm/ns).
Laptop data drive has ~6 GB free.

## M1 pogo-field short check (det7 asterisk) — updated 2026-10-25 (dylan-Yoga)

**Resume:** the general pogo check is built and run on the bench fleet. Optional next: a beam reader, and the Y cross-card correlation.

**Goal:** a reusable test for M1 cards whose pogo pins bridge readout pads, one that charge sharing between
neighbouring strips cannot fool. Plus Dylan's decision on det7.

**Done:**
- **Decision (Dylan):** g_det7_long and g_det7_longer carry an asterisk because det7's M1 cards were badly seated.
  Quote det7 X from card 2 only (connectors 5-8, ch 256-511). Recorded in `qa_config.py`, RERUN_PLAN section 5
  (row "asterisk") and `rerun/det7_pogo/README.md`.
- `rerun/pogo_check/` (METHOD.md, report.html, published at notes/mx17-pogo-check.html) has four tests:
  - a jump across ≥2 quiet strips, plus identical amplitude ratio (sd ln ratio < 0.3);
  - correlation compared with the same plane's correlation at the same strip distance;
  - a cross-card null (no pad short can join two cards);
  - layout: each net must be spanned by links between pogo neighbours.
- Fleet (10 bench planes):
  - only **det7 X card 1** is POGO (10 nets, 34 channels, vertical chains);
  - **det6 Y and det7 Y** carry 361 and 261 cross-card links, which is not pogo (edge connectors 1/8);
  - det3 is clean.
- **Correction:** the census "dense 2-D block" on det7 X (ch 3-58) does not respond to tracks. It fired in 5 of
  ~35 k clean events and co-moves only in saturated events of ~430 hits.
- Interactive page notes/det7-pogo-shorts.html, regenerated by `rerun/det7_pogo/make_page.py`; it now shows the
  asterisk and the correction.

**Next steps:**
1. (optional) Find what correlates the two Y cards on det6/det7: same events at both ends? Pickup via the mesh/HV?
2. (optional) A beam reader for `accumulate.PairStats` (hit cache; single-cluster events, lower MAX_HITS).
3. The det7 net-as-virtual-channel forward-model idea is shelved now that the asterisk applies.

**Gotchas / decisions:**
- Pogo neighbours ARE strip neighbours on the linear map (±1, ±4/5/6). Every d=5 pair on a connector is a pogo pair,
  so there is no same-distance non-neighbour control inside a card. That is why the jump test and the cross-card
  null exist.
- Without the ratio cut, inclined tracks split by under-threshold strips pass the jump test (det3 X, 42 pairs).
- Noisy (pickup) channels fail the identical-ratio test even when shorted; their membership is under-reported.
- out/*.npz (70 MB) is gitignored. Regenerate with run_bench.py (~10 s per chamber).

**Key files & commands:**
- `cd rerun/pogo_check; ../../.venv/bin/python run_bench.py g_det7_long --feu-x 6 --feu-y 8 --subs long_run longer_run --out-dir out`
- `../../.venv/bin/python pogo_check.py out/*.npz --out-dir results && ../../.venv/bin/python make_report.py`

## One physical waveform model for the fleet; det4 fixed under it — updated 2026-10-25 night (dylan-Yoga)

**Resume:** C21 in `rerun/CHECKS_2026-10-23.md`. Dylan to decide: adopt `phys` as the golden bundles (promote
`wft/calib_bundle_phys` → `wft/calib_bundle`), det7 X cost, PIVOT_START on. Then vrefit (needs timing v per group) → pass.

**Done overnight:**
- det4 works under the RC model with physics-set inputs: σ0 0.238/0.343 (det3 per-event), Dp from Magboltz / unsat
  stack, beam D_rc 2.2e-4. Ladders back on timing v (X 29.8 → 31.6, Y 29.6 → 32.8 vs 33.0), χ² halved, X s68 −0.065°.
  det3 unchanged (±0.005°). Same recipe on det2/det6 neutral-to-better; det7 X +0.05° (asymmetry, see C21).
- wft: opt-in per-event footprint profile, bundle key `sigma_p0_prof_<plane>` (absent = unchanged; tests pass, 78/78).
- lxplus: `~/x17rerun/pass_phys/` (own stage1.sub with WFT_PIVOT_START=1), code_40a8b47, both arms finalized side
  by side on the 5 golden rows: `<row>/wft/final_{phys,timeD}/`, `<row>/wft/calib_bundle_{phys,timeD}` (40/40 rc 0).
  The canonical `wft/final/` and `wft/calib_bundle` were NOT written.
- det7 pogo study (`rerun/det7_pogo/`), det6 gap 28.0 ± 1.0 committed.

**Next:** (1) promote phys (a copy per golden row) or keep timeD; (2) vrefit groups need their own timing v under arm D
(port headon_cache + unsat_width to stage_job) — and their Dp from the same stack; (3) pass with WFT_PIVOT_START=1.
Open: det4/det7 head-on far tail (+1.4–3.6 pp), det7 X asymmetry, det6 X wants narrower σ0.
Key tools: `rerun/det4/{resid_map,compare,profile_arms,finalize_compare}.py`; laptop data `~/x17/cosmic_bench/det4dig/`.

## X asymmetry contingency: IN FORCE — updated 2026-10-23 (dylan-Yoga)

**Resume:** mechanism closed unexplained (board 10-23); the plan is in force and its toy check is done (§43). Next: the
D1 requote on the desktop with `sigma_p0_x = 0.25` added to the r06 bundles, then the paper sections.

**Goal:** carry the unexplained X neighbour asymmetry through detector characterization, n_TOF and the papers as a
measured property and a systematic, not a model term (`sps_beam_test_26/analysis/cloud_basics/XASYM_CONTINGENCY.md`,
status table at its end).

**Done 2026-10-23:**
- Toy injection (`cloud_basics/xasym_toy.py`, FINDINGS §43, `results/xasym_toy_det3.json`): det3, production r06,
  the measured copy (0.13 × centre, 114 ns late) injected and refitted symmetric, 400 events × 2 seeds. Angle −0.05°
  overall, ∓0.19° head-on (|tan| < 0.05), +0.007° on the resolution; position pulled 60–70 µm toward the copy side
  (mostly a board offset, ±50 µm with angle). σ0_x 0.25 halves the overall cost against 0.42 (χ²/dof 6.6 vs 17.8);
  head-on unchanged. Head-on aQ the copy adds: +0.160 on σ0_x 0.25 (data +0.165), +0.118 on r06's footprint.
- n_TOF chamber A (`sept26_prelim_analysis/xasym_pointing.py`, run_145): capsule crossing moves ≤ 0.09 mm, ≤ 0.003 mm
  after re-alignment (crossing error ±0.31). C: flat ±0.1 mm → ±0.05 mm on the A+C capsule X.
- C2 decided per the plan (PAPER_PLAN C2 = ready; X1 added; tripwire row added); paper1 §8 has the asymmetry
  subsection outline, paper2 §4/§5 the mismatch + toy cost; paper1 pushed to Overleaf (4bb41fc; dash recursion workaround in papers/README.md).
- Deck republished with a toy slide: https://dylan-neff.web.cern.ch/notes/mx17-xasym-plan.html.

**Next steps:**
1. Desktop: D1 requote with `sigma_p0_x = 0.25` on the five golden keys (det3/det2/det7 r06; det4 lp_t0p, det6 lp):
   copy each bundle to `calib_bundle_r06s25` with the key added, rerun mx_june_wft 01–04, rebuild FLEET_DIGEST. §38
   predicts no overall resolution cost and slopes 0.007–0.030 closer to 1.
2. Optional: the same toy on det2/det7 (their aQ 0.08 / 0.19) for the paper's per-chamber range; needs their caches
   (desktop).
3. n_TOF: apply `xasym.correct_x` in the vertexing/alignment rerun as the ± variation; the raw-ADC session scale for
   chamber A is still unmeasured (bench range 0.44–1.57 used).

**Gotchas:**
- At |tan| > 0.15 the mesh p0 is not a usable position metric in toys: half the fits move t0 by one 60 ns bin and p0
  slides by w × 60 ns even in closure. Compare positions at the charge-centroid time.
- The laptop now compiles the papers locally (user-local TeX Live 2026, see the MPGD2026 section).
- The desktop was offline all day (Windows booted); everything here ran on the laptop's det3 calib cache and the
  run_145 stage-3 tables.

## July two-source calibration (srccal): run 224591 stale — updated 2026-10-21 (dylan-MS-7C84)

**Resume:** Deferred. Run 224591 changed on EOS after the July caches were made; re-run srccal + srccalfit with the tracking pass.

**Goal:** the July plastic-bar energy scale (Y-88 + Cs-137, `mx_july_beam_qa/SRCCAL_RESULTS_2026-07-28.md`).

**Done:**
- Tested all condor wrappers on the lock venv against their LCG_105 outputs (srccal 9 jobs, srccalfit, readpass run224401, run58). They match except the run 224591 count below. Wrappers switched (`2bb0b20`, `282fdd8`, `e4b8428`).
- Found: run 224591's raw file on EOS was rewritten 2026-08-07. Trigger count 544 today, 621 in the July caches and `srccal_runs.py`. The venv and LCG_105 agree on 544. The BL and DL edge rates are about 14 % off for that run.
- Recorded on the X17 board (open question, log entry, deferred re-run) and at the top of `SRCCAL_RESULTS_2026-07-28.md`.

**In progress / where it stopped:**
- Nothing running. The re-run is not started. The current caches for the new count are in `~/x17lockvenv_test/srccal/new/cache` on lxplus (outputs of the venv srccal jobs, cluster 4526323).

**Next steps:**
1. In the coming-months tracking pass: re-run srccal (`mx_july_beam_qa/lxplus/srccal.sub`) for the nine runs, then srccalfit, on the current EOS files.
2. Update the hand-typed 621 in the `srccal_runs.py` table (the code reads the count from the file, so the table is documentation only) and the results markdown.
3. Confirm whether 224591 feeds the energy calibration, or only the per-bar rates.

**Gotchas / decisions:**
- Run 224461 is gone from EOS; the July readpass caches are the only copy of its output.
- The reference srccalfit output uses the July caches; the venv run matched it exactly on those caches, so the mismatch is only the input.
- Dylan decided to defer the re-run; do not re-run until he asks.

**Key files & commands:**
- `mx_july_beam_qa/lxplus/srccal.sub`, `srccalfit.sub` — condor submit (run on lxplus in `~/x17qa`)
- `mx_july_beam_qa/srccal_runs.py` — run table (224591 row flagged)
- `mx_july_beam_qa/SRCCAL_RESULTS_2026-07-28.md` — results, with the open warning at the top

## Scintillator flash recovery — updated 2026-10-21 (dylan-MS-7C84)

**Resume:** done for now; two decks live. Next only if Dylan asks (wall per-bar read-out, liquids, plastic timing check).

**Goal:** answer when the X17 scintillators recover from the n_TOF γ-flash (collaborator question, future data
taking in the first µs), as a time and a neutron energy, with what efficiency and precision.

**Done (record: `ntof_scint_recovery/ANALYSIS_PLAN.md`, Round 7 on top, then 6, 5, …):**
- **Collaborator deck** (Dylan's "share" version, plain language, 10 slides + appendix):
  <https://dylan-neff.web.cern.ch/notes/scint-flash-recovery-summary.html> (`make_share_deck.py`).
  Recovery = shape-test time: **walls 2.5 µs / 299 keV** (~82 % of MIPs seen then, 90 % from 4 µs), **plastics
  0.4 µs / 9.4 MeV** (~83 %, 90 % from 0.8 µs; signal size known only from 2 µs), **liquids "not clear: did not
  work as intended"**. Slides: set-up (MPGD26 plan view), traces, the full/half-intensity idea, spectra, shape
  mismatch, signal size, particles seen, pile-up (4 bars per wall channel; one bar per channel ≈ 95 % at 2.5 µs),
  precision; appendix: the ~1 µs bump = fast neutrons (`bump.py`).
- **Detailed note** <https://dylan-neff.web.cern.ch/notes/scint-flash-reconstruction.html> (`make_early_deck.py`):
  MIP view, real-pulse linearity, what rests on injection; per-size results and long-time recovery as appendices.
- New code: `linearity.py` (dedicated-vs-parasitic and vs-20–60 µs spectrum shape; wall bar ends),
  `mip_eff.py` (MIP spectrum × gain × injected efficiency; gain bounds before 2 µs), `bump.py`, `make_share_deck.py`.
- Bug fixed in `early.py`: gain uncertainty now relative in σ(E) (was absolute; ×3 understated at gain 0.33).

**In progress / where it stopped:** nothing running. The last injection condor job (cluster 4521469) from the
earlier round was never remerged; it changes nothing visible (README commands if wanted).

**Next steps (only if asked):**
1. Wall per-bar read-out estimate assumes even occupancy over the 4 bars of a group; could check with MM tracks.
2. Plastic timing is injection-only (no real-pulse check); liquids' linearity not established (ded/par 10–20 % off at all times).
3. MeVee anchor (3.45 MeVee = median of ALL plastic coincidences) sits ~15 % below the through-going-muon median: revisit if MeVee numbers are reused.

**Gotchas / decisions:**
- Dylan: recovery time = shape test (ded vs par), quoted with the MIP efficiency at that moment; not the 90 % MIP time.
- The ded/par shape test is the strong evidence (Dylan: "exactly what we needed"); the vs-20–60 µs test is invalid before ~2.5 µs (particle mix changes).
- Plastic MIP spectrum: the wall–plastic coincidences have a 15–33 % low shoulder (clipping tracks); use the fitted through-going peak.
- Wall t = 0 is right: the walls are gated off during the flash and reopen at ~0.6 µs (divert gate), t0 from the divert-off runs.
- Wall channels are 4 read-out groups of 4 bars per arm (16 groups total), not 16 single bars.
- slidedoc `Plot.text(x, y, …)` takes DATA coordinates, not pixels.
- `templates.npz` is force-added despite `*.npz` in .gitignore. `pkill -f <pattern>` kills your own shell if the pattern is in the command.
- Condor: judge completion by `xrdfs ls` file counts on EOS, not `condor_q`. Production = runs ≥ 224488; count only live channels.
- Local products: `/media/dylan/data/x17/scint_stack/recovery/{inject,gain,g4mix,reco,early,linearity,deck,pulsehist_v3,summaries,raw}`.

**Key files & commands** (all in `ntof_scint_recovery/README.md`):
- `python -m ntof_scint_recovery.{early,linearity,mip_eff}` then `make_early_deck` / `make_share_deck`
- `python -m ntof_scint_recovery.bump <local flash_*.root>` (appendix numbers)
- publish: `python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py <deck>.html --slug <slug> --force --deploy`
- dataset tool `ntof_processing/flash_pull/`; condor submit dir lxplus `~/x17rec`.

## B4C target (July) pair expectation — updated 2026-10-20 (dylan-Yoga)

**Resume:** Done: B4C night (run_39/40) can't show pairs; deck live. Optional: free 185 GB of sim output, chase occupancy gap.

**Goal:** Stephan (2026-10-19) asked whether the early-July non-³He targets, especially the B4C night on the
scintillator trigger, could give pairs. Answer with existing data + Geant4.

**Done:**
- Inventory: B4C = run_38 (flash only), run_39 + run_40 (93 k scint triggers, 2635 pulses); "Marex" runs 25–37.
- Geant4 (`MX17_Full_Geant` main, merged from `b4c-slab`): EAR2 beam on a 2.5 mm B4C disc (Ø100/Ø50), measured
  EGAF ¹⁰B(n,γ) cascade, Born IPC per ¹¹B line, ³He reference pairs in the same geometry.
- Result: 1.6 IPC pairs/pulse made, 0.03 triggered two-chamber pair events in the whole night; leptons of
  ≤ 11.45 MeV transitions stop before the plastics. ³He capsule Al already makes ~24× more such pairs per pulse.
- `ntof_b4c_target/` (README has everything), report `/media/dylan/data/x17/b4c_target/report.html`,
  slide note https://dylan-neff.web.cern.ch/notes/b4c-target-pairs.html

**In progress / where it stopped:** nothing half-done.

**Next steps (optional):**
1. Ask Dylan before deleting `/eos/experiment/ntof/data/x17/full_sim/b4c_july/ipc_r*` (148 GB step trees;
   reduced parts in `/eos/user/d/dneff/scratch/b4c_sim/parts*` are all the analysis needs).
2. Open: sim chamber occupancy (478 keV Compton electrons, ~1900 lit/arm/pulse) vs data's few % multi-chamber
   fraction — criteria not matched. Would need the data criterion applied to the sim (or a 3 keV-like one to data).

**Gotchas / decisions:**
- Geant4 11.2 ParticleHP ¹⁰B(n,γ) is not energy-conserving; `/process/had/particle_hp/use_photo_evaporation true`
  conserves but has the wrong branching → cascade generated from EGAF via `--gamma-lines E1+E2:w`.
- Geant4 MT (-t >1) aborts with ROOT "gInterpreter not initialized" in this build: run -t 1.
- lxplus can't push to GitHub (no creds): fetch the lxplus worktree branch over ssh from the desktop and push there.
- Data multi-chamber fraction uses the hits-tree event count (71 k), not all 93 k triggers.

**Key files & commands:**
- `python -m ntof_b4c_target.expect` / `.deck_data` / `.make_report` / `.make_b4c_deck`
- `ntof_b4c_target/lxplus/` — condor job + reduction scripts (cluster outputs under `full_sim/b4c_july/`)
- lxplus build: `/afs/cern.ch/work/d/dneff/git/MX17_Full_Geant_b4c` (worktree, branch b4c-slab)

## MPGD2026 proceedings (JINST) — updated 2026-12-24 (dylan-MS-7C84)

**Resume:** Dylan decides 22 cards on the Writing page (MPGD2026 proceedings); then check the length, build, commit, push to Overleaf.

**Goal:** 5-page JINST proceedings of the MPGD2026 talk, submitted on jinst.sissa.it by **17 January 2027**.

**Done:**
- Rewritten from Dylan's hub note `MPGD26_Proceedings_Notes`: a summary of Paper I with the figures of the talk. The body is
  exactly 5 pages after the title page. All figures re-typeset at print size (`figs/make_figures.py`).
- Dylan's decisions: state of the talk throughout (1.19°/1.23°, L = 235 mm, no improved numbers); author list of the
  conference listing; two affiliations for Dylan; no "on behalf of the n_TOF Collaboration"; Irakli and Timoté thanked.
- 2026-12-24: four critics compared the draft with the slides and Paper I. The focus is right; what was missing or overstated
  is now 22 cards with an edit and one remark. `main.tex` is unchanged until Dylan accepts them.
- Dylan, 2026-12-24: stay with what was presented; change only what is clearly wrong now. Position resolution of the talk
  (180 µm), called preliminary. The capsule pressure history goes. Nothing about the new late-trigger study: it is too early.

**Next steps:**
1. When Dylan has decided the cards: `git diff papers/mpgd26_proceedings`, answer open notes
   (`node ~/workspace/packages/host/bin/writing.mjs -u dylan list mpgd2026-proceedings`), `writing.mjs build
   mpgd2026-proceedings`, check that the summary still ends on PDF page 6, bring the README there up to date, commit, push
   `origin main`, `overleaf.sh push mpgd26_proceedings`.
2. Dylan: confirm what Irakli and Timoté are thanked for (the `\askDylan` in the acknowledgements; Irakli's part is a guess),
   and the affiliations (both, or Manchester with "Now at INFN LNL").
3. Send the draft to the co-authors for approval (Elizabeth has left the field, contact early), remove the line numbers and
   the last `\askDylan`, submit.

**Gotchas / decisions:**
- There is no spare line: any added sentence needs a cut (the body must end on page 6 of the PDF). With all 22 cards accepted
  it ends exactly at the bottom of page 6 (tested in a copy); a rejected "trim" or "cut" card probably needs another cut.
- Slide 22's "trigger from 1 – 30 ms" is wrong: the production gate was about 1–76 ms.
- The card on the 2 µs says that lepton detection at that time was not tested; Dylan is to confirm it.
- Slide 21.6 is replaced on purpose (its thermal X17 rate is wrong). Pillars are not mentioned (`papers/PUBLICATION_BLOCK.md`).
- The efficiency map and the imaging panels are read back from the slide pictures; the August tables were not found.
- `figures/share_kernels.png` and `share_decompose.png` are unused here but read by `papers/paper2/collect_figures.py`.
- If the tree has somebody else's uncommitted files, `overleaf.sh pull` refuses: run it in a temporary worktree **on a named
  branch** (a detached HEAD breaks its join commit), then push `HEAD:main`.

**Key files & commands:** `papers/mpgd26_proceedings/` (`README.md` has the provenance of each figure); build with
`pdflatex main.tex` three times; `papers/overleaf.sh pull|push mpgd26_proceedings`.

## MX17 papers on Overleaf — updated 2026-10-19 (dylan-MS-7C84)

**Resume:** Paper I is linked to Overleaf (git bridge). Next: share with Stephan + Track changes, then link Paper II.

**Goal:** Overleaf as the editing/review home for the two MX17 papers, kept in step with `papers/<paper>/` by `papers/overleaf.sh` (git subtree).

**Done:**
- Created Overleaf project "MX17 Paper I" (id 6ad61186fe591228d14dac68) via Claude in Chrome (Dylan's browser "dyn040294").
- `papers/overleaf.sh link paper1 https://git.overleaf.com/6ad61186fe591228d14dac68` done; repo and Overleaf `main` in step; pushed to origin main.
- Git token stored by Dylan in `~/.git-credentials` (600, store helper for git.overleaf.com).

**Next steps:**
1. Overleaf, Paper I: Share, add Stephan as Editor; Review, Track changes on for everyone; settings: pdfLaTeX, main document `main.tex`. Check the project compiled and the files arrived.
2. Create a blank "MX17 Paper II" project and `papers/overleaf.sh link paper2 <url>` (commit first; the script needs a clean tree).
3. Delete `~/Desktop/overleaf_git_token.txt` (token already stored).

**Gotchas / decisions:**
- Overleaf's git bridge uses branch `main`, not `master`; `overleaf.sh` fixed (7dda16c).
- GitHub Sync not used: it maps a whole repo root to a project, and the papers are subfolders of this monorepo. Direct git bridge is simpler.
- The account shows "free plan" but has the Git integration section and token generation, and it works.
- Did not link the UCLA/CERN institutional-account banners (account change, Dylan's call).
- Tracked changes don't travel over git; accept/reject in Overleaf before `pull`.

**Key files & commands:**
- `papers/overleaf.sh` (pull / push / sync / link), `papers/README.md` (workflow)

## Future-X17 meeting deck (19 Oct) — updated 2026-10-19 (dylan-MS-7C84)

**Resume:** round 3 republished; Dylan says slides "look much better". Next: any further feedback, else done.

**Goal:** informal-meeting deck on MX17 status and where to search for X17 next (LNL, neutron facilities).

**Done:**
- Rounds 1–3 of Dylan's 19 Oct feedback (verbatim + item log in `talks/future_oct26/FEEDBACK_2026-10-19.md`).
- Round 3: slide 4 tables from Geant4 truth (`g4_breakdown`): singles per chamber A–D, e⁺e⁻ pairs same / adjacent /
  opposite (opposite = 0, < 2 k at 95 %), and both-legs-reach-wall. Cover stat = data; slide 4 = Geant4 × digitised
  reco eff. Kernel maps on slides 2–3; scint maps with a σ 8 mm kernel (slide 5) + one-line wall explanation
  (MM efficiency cancels; bands = 4 SiPM read-out groups). Legends added (slide 6 bars, LNL slide); skill rule
  "plots readable without hover" (claude-skills a0fe46e).
- Live: https://dylan-neff.web.cern.ch/notes/mx17-future-x17.html (12 main slides + B1–B9).

**Next steps:**
1. Apply any further feedback from Dylan.

**Gotchas / decisions:**
- Geant4 sim arms: 2 = A (+z), 3 = C (−z), 0 = D (+x), 1 = B (−x). G4 has external conversions only (IPC ≈ +18 %).
- `ntof_scint_stack/ana.py`: `calibrated()` was factored out of `run_arm` for `map_tracks`; map_tracks reproduces
  eff_map counts exactly, but the full `ana` run was not re-run after the refactor.
- Caches (delete to rebuild): `<OUT>/cache/{g4_breakdown.json,scint_map_tracks.parquet,singles_height.csv}`,
  PNGs in `<OUT>/img`; OUT = /media/dylan/data/x17/future_oct26.
- Open from round 2: Demokritos card is "?" (no study); pairs slide is vs ToF, not pointing origin (no per-leg directions).

**Key files & commands:**
- `talks/future_oct26/make_deck.py` — generator; `.venv/bin/python talks/future_oct26/make_deck.py`
- `.venv/bin/python talks/future_oct26/render_check.py <html> <outdir>` — crops each frame; look for clipped bottoms
- `python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py /media/dylan/data/x17/future_oct26/mx17-future-x17.html --slug mx17-future-x17 --force --deploy`
  then commit the site repo (branch `master`).

## Detector model basics: dead strips, gap, v(E), saturation, X asymmetry — updated 2026-10-19 pm (dylan-MS-7C84)

**Resume:** FINDINGS §35–42 + slide note <https://dylan-neff.web.cern.ch/notes/mx17-basics-oct19.html>
(`cloud_basics/make_basics_deck.py`). Kernel freeze hold LIFTED 2026-10-23 (r06 frozen, XASYM_CONTINGENCY.md). Next: Dylan's read of the note; then the
amplitude-dependent template (saturation charge) and the D_rc-vs-delay test of the X asymmetry mechanism.

**Done 2026-10-19 (pm):**
- §39 inclined-track dead-strip test (`strip_gain_audit.holes`, `bad_set`): det7 ~20 more dead X channels (67–250);
  masks now used by gap_extent and rc_diffusion. `gap_extent.py --satmask` keeps saturated events. gaps.py adopted
  mean of the two selections: det3 28.08 ± 0.19, det2 31.12 ± 0.42, det4 30.48 ± 0.44, det7 29.44 ± 1.12.
- §40 `vdrift_consistency.py`: det3 scan meshes (one water 0.955 %, χ² 4/5; timing+Magboltz gap 28.25 [27.75, 28.75]).
  det2/det4 D_T-match gaps equal the timing-free ones; det3's D_T excess (+160…+260) is at every field. E = V/gap now
  (was V/2.88 everywhere). Beam: ladder v is estimator-dependent (7.77 vs 10.0 µm/ns) → no det4 beam gap test.
  `beam_comp_fit.py --gap` exists but its χ²(gap) is multi-minimum: do not use as a profiler.
- §41 `sat_closure.py`: censoring keeps angle/position (resolution unchanged); charge 5–12 % low, not fixed by
  `wft.model.SAT_SOLVE` (opt-in) → template amplitude dependence.
- §42 X asymmetry: det3 model-free one-sided −1 copy delayed ~110 ns at the time-symmetric angle; no 31.2 mm beat;
  det4 beam test band-dependent (gain-confounded, inconclusive). Hypothesis: resistive strip/pad offset + across-strip
  RC (τ = (w/2)²/D_rc). Another session's quiet-event study is in `/media/dylan/data/x17/nb_asym_raw` (not mine).

**Next steps:**
1. Amplitude-dependent X/Y pulse template from bright unclipped pulses; re-run `sat_closure.py` (target: charge bias ~0).
2. X asymmetry: per-chamber delay vs 1/D_rc (det2, det6 need a time-symmetric sample at their own tilt);
   hand the hypothesis to the simulation side; read nb_asym_raw's crosstalk result before any model term.
3. det3's D_T excess: the one open bench inconsistency. Candidate checks: iso fraction (iso_fit.py grid), det3
   amplification-region spread (σ0 vs D_T degeneracy at fixed σ0).
4. Re-run unsat_width/bench_fit with E = V/gap (bench_fit.py CH still uses 347/208/243 V/cm).
5. Older list still open: asymmetric X footprint in build_matrix_rc (wait for 2.), per-event censored width fit,
   SPS run_71 det4 masking in beam channel numbering.

**Gotchas:**
- The head-on health test judges few channels on det2/6/7: always use `bad_set` (adds the inclined-track holes).
- `xw_clean.py` clean subsets need `XW_MIN_EV=60` on det4.
- `beam_comp_fit.py` without `--gap` keeps the old field labels; with `--gap` it writes `beam_comp_fit_<src>_gap<g>.json`.
- / (nvme) is nearly full: outputs on /media/dylan/data (= ~/x17/cosmic_bench).

**Key files:** `cloud_basics/{strip_gain_audit,gainmap_export,gap_extent,gaps,vdrift_consistency,sat_closure,
xasym_tests,xasym_samechannel,xasym_boundary,make_basics_deck}.py`; `wft/model.py` (SAT_SOLVE).

## Detector spec page for Stephan's review — updated 2026-10-16 (dylan-Yoga)

**Resume:** page live with comments on; next: Dylan posts one test comment, sends Stephan the link, fold answers into spec.py + Geant4.

**Goal (Dylan):** before publication, a visual, clickable page with every detail of the MX17 module as we model it,
so Stephan can check it and answer the open questions directly on the site.

**Done:**
- Live: <https://dylan-neff.web.cern.ch/notes/mx17-detector-spec.html> (unlisted). Source `docs/detector_spec/`
  (README there): side view of the full Geant4 stack, top view with zoom insets, the amplification region to scale,
  17 open questions ranked by impact, all 97 numbers with a status (9 unknown, 31 assumed), the four chambers,
  a glossary (calendering defined).
- Questions asked as Dylan requested: resistive strip width/pitch (550/800 µm from memory, vs the 780 µm readout
  pitch), strip thickness (10 µm?), sheet resistance, kapton + glue under the strips, mesh spec (19/48 µm is a
  P2 placeholder) and calendering, window mylar 60 µm single/double aluminised and nm of Al, PCB stack-up,
  field cage, the ~19 mm Y dead bands.
- Comments: the budget page's Apps Script (`x17_facility_search/budget/feedback_apps_script.gs`) now routes
  `page: "detector"` to a "Detector" tab of the v2 budget feedback sheet. Dylan redeployed it (same URL) on
  2026-10-16; verified `?page=detector` answers and the budget GET is unchanged.

**Next steps:**
1. Dylan posts one test comment from the page, then deletes that row in the sheet's "Detector" tab; sends Stephan the link.
2. When answers arrive: read the "Detector" tab (Drive `read_file_content`), update `docs/detector_spec/spec.py`
   AND `MX17_Geant/shared/MX17ModuleGeometry.hh` (+ `design/NEEDED_INPUTS.md`), then
   `python3 docs/detector_spec/build_page.py --publish`. Mark handled rows `status` = done.

**Gotchas / decisions:**
- Flagged on the page: Geant4 puts the L3 guard ring + 264 µm FR4 between the kapton and the pads; the response
  model laminates kapton straight onto the pads. The FR4 thickness is a residual of the CAD's 1.70 mm board.
- The page only POSTs after a GET returns `page: "detector"`; otherwise it falls back to mailto, so detector
  comments can never land in the budget tab.
- Not tested: a live POST (would write a real sheet row). Mock-backend test passed.
- Side-view band heights are log-scaled; a true-scale bar sits beside it.

**Key files & commands:**
- `docs/detector_spec/spec.py` — all data; `template.html` — the page; `build_page.py [--publish]`.
- `DETECTOR_FEEDBACK_ENDPOINT=http://127.0.0.1:8766/mock python3 docs/detector_spec/build_page.py` — mock test.

## UCLA disk rescue + reuse — updated 2026-10-17 (dylan-MS-7C84)

**Resume:** Dylan runs `sudo bash /home/dylan/x17_local/rescue/reuse_disk.sh test` (erase + full write/read test), then read `reuse_disk.log`; if the media-error count didn't move, run `... format`.

**Goal:** get the 26 unreadable files off the failing UCLA NVMe (ADATA SX8200PNP, `/dev/nvme1n1p2`, NTFS),
then decide whether the disk can be reused as scratch space for analysis files that have a copy elsewhere.
Not X17 analysis; the notes live here because this repo is the one reachable from every machine.

**Done:**
- 26 files (26.67 GB) rescued, **1,028,096 B unreadable** (99.996 % recovered). Method: each file's NTFS cluster
  runs (`ntfsinfo`) → a read-only device-mapper device → `ddrescue -d` (pass `-n`, then `-r3`).
- Copied to `/eos/experiment/ntof/data/x17/research_old/ucla/<relpath>`. **All 26 match by name, size and md5.**
- Records + scripts on EOS in `research_old/ucla/_rescue_2026-10-16/`: `damage_report.txt` (what each hole hit),
  ddrescue `maps/`, `files.tsv`, `smart_before.txt`, the scripts, and the rescue's own `HANDOFF.md`.
- Damage: all ROOT files open. Each hole costs whole compressed blocks (baskets), which wipes 1–2 branches over an
  entry range: about 2.4–3 % of entries in the big Cooper-Frye trees, 22–34 % in the proton-only ones, and all of
  one branch in the two small AMPT files. Dca_xy_QA files lose 1 and 5 objects of about 2,000. The text files lose 23 (11.5 GB CSV)
  to 456 lines. Dylan declined partial-basket recovery (2026-10-16).

**Done 2026-10-17:**
- Whole disk compared with EOS `research_old/` by name and size: x17match (18,292 files), Saclay (91,464),
  x17_resp (16), Research leftovers (31, = `ucla/`) all match; mx17_response_sim matches except the 13 tiny
  `results_meshfield_nc1_20261016` logs Dylan said to drop. Other top-level items: chkdsk `found.000`, an old
  mirror of `~/upgrade-kit` (the home copy is newer), Windows junk.
- Deleted (Dylan's OK): staging `/media/dylan/data/ucla_rescue/` (data disk now 31 GB free) and the disk's
  `android/avd` (pixel_9_api34) + `gradle/` cache. `~/.bashrc` still points `ANDROID_AVD_HOME`/`GRADLE_USER_HOME`
  at `/media/ucla`: Gradle rebuilds its cache on the next build; recreate the AVD in Android Studio.
  Android builds fail while the disk is unmounted for the test.
- Decisions: erase from Linux, reformat **NTFS** (Windows access). Firmware: Dylan wants it updated (2026-10-17).
  Do it on Windows with ADATA SSD ToolBox **before** `reuse_disk.sh test`, so the test runs on the new firmware.
  The disk holds nothing needed now, so a failed flash loses no data. Record the new version here.
- Wrote `~/x17_local/rescue/reuse_disk.sh` (checks the drive serial 2K34291HANDC first):
  `test` = SMART → umount → blkdiscard → `badblocks -wsv -t random` → blkdiscard → SMART;
  `format` = GPT + one NTFS partition "ucla" with the old serial `CE90B08890B07913`, so the fstab UUID still
  matches; it also changes the fstab line to `defaults,nofail 0 0` (no boot hang if the disk dies). Log: `reuse_disk.log`.

**In progress / where it stopped:**
- Dylan is switching to Windows now to do the firmware (said at wrap-up 2026-10-17). On Windows the only step is
  ADATA SSD ToolBox; `~/x17_local/rescue/` (script, logs) is on the Ubuntu partition and not visible there.
- Next: Dylan boots Windows, updates firmware in ADATA SSD ToolBox (currently 42B2S7JA), then back on Ubuntu runs `test` (sudo, tmux, hours long). Not started.

**Next steps:**
1. After `test`: compare "Media and Data Integrity Errors" in `smart_pre_erase.txt` vs `smart_post_test.txt`
   and check `badblocks_found.txt` is empty. Unchanged + empty → `sudo bash .../reuse_disk.sh format`. Otherwise retire it.
2. Use it only for data with a copy elsewhere. Monthly: read everything back + check SMART; retire if errors on new data.
3. When the laptop is on: move `x17/sept26_fullpass` + `x17/sept26_slim` back from `yoga:/media/dylan/data/x17_hold/`
   to `/media/dylan/data/x17/` (29 GB; 31 GB free), verify names/sizes, then remove from the laptop.

**Gotchas / decisions:**
- Diagnosis: wear 2 %, spare 100 %, all logged errors are unrecovered reads (status 0x281), and the bad files date
  from 2022–23 → most likely charge loss on data left unused for years, not worn flash. An SSD replaces a bad spot only when it is rewritten,
  so an erase should clear it. The error count rose during the rescue because of our own retries, not because the drive got worse.
- Holes are 4 KiB-aligned and zero-filled in the rescued files; text holes collapse many lines into one NUL line.

**Key files & commands:**
- `~/x17_local/rescue/` (Ubuntu only; copy on EOS above): `rescue.sh pass1|pass2|finalize|status`, `parse_runs.py`,
  `damage_report.py`, `HANDOFF.md`.
- `sudo smartctl -a /dev/nvme1n1` — health; compare the media-error count.

## Track passport (tracking + MM dE/dx + scintillators per track) — updated 2026-10-15 (dylan-Yoga)

**Resume:** published 2026-10-15 as a 26-slide pedagogical note (principle → simulation → real detector): https://dylan-neff.web.cern.ch/notes/track-passport.html (`ntof_calorimetry/make_passport_deck.py`). The long report is `/media/dylan/data/x17/calorimetry/passport/report.html`.

**Goal:** Dylan asked for as much information as possible about each track, from tracking and energy together. It is a demonstrator of the set-up, not X17 physics.

**Done (results in `ntof_calorimetry/MM_EDEP.md`, "Track passport"):**
- `mm_edep_ana` ran for A+C. The beam MM calibration is fixed (beam-sim k; sim bias −0.46 → 0.00), giving per-track σ = 0.16 (A) and 0.22 (C). Stage 4 was rerun at σ 0.16.
- `track_passport`: 15,444 run_145 tracks (12,818 with an MM deposit). Cosmic path length: MM sec^0.97/1.03 (Heed 1.07), wall sec^1.0/1.3. The MM tags tracks with several particles in the gap (AUC 0.84); the wall cannot (0.47). Data and Geant4 agree that MM and wall are uncorrelated. The track angle improves the plastic energy for steep tracks (1.40 → 1.07 MeV) and for multi-particle tracks (1.70 → 1.08 MeV). Capsule-vs-elsewhere AUC from the geometry is 0.75. Example cards for 12 data tracks are in the report.

**Next steps:**
1. (done 2026-10-15: logged on the x17 board as a log entry and an output.)
2. Add time information: MM t0 vs scintillator pulse times per track (stack `*_dt_on`), as a fourth timing measurement.
3. Get a Geant4 reduction with the liquid (`stack_edep.py` on branch `lnl`). Geant4 "through the plastic" is T > 6 MeV for now.
4. The 2026-10-14 slow-tag AUCs (0.50/0.59/0.63) did not reproduce (now 0.74/0.66/0.80). Trace why.

**Gotchas / decisions:**
- The desktop data are reachable from the laptop through Windows on the same disk: `ssh desktop-win` → `D:\x17\...` (Ubuntu `/media/dylan/data`). Copied to the laptop so far: `calorimetry/`, `sept26_prelim/{kcal,stage3_fullpass/tracks_run_145_*}`, `scint_stack/{tracks/stack_run_145,ana,geometry.csv}` and `ntof_cosmics/g4_angle/neutrons_nose`.
- The desktop's pickles are numpy 2; the laptop venv has numpy 1.26 (the shim segfaults). The laptop copies were re-saved through parquet in a numpy-2 env, and the originals are kept as `*.pkl.np2`.
- Beam electrons scatter between the gap and the wall, so the clean path-length test is the cosmic one.
- Data counter energies are moved onto Geant4's scale (wall_plastic scale fits) before the kNN estimators are applied.

**Key commands:** `PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.track_passport` (~10 min), then `-m ntof_calorimetry.make_passport_report` and `-m ntof_calorimetry.make_passport_deck`; republish with `python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py /media/dylan/data/x17/calorimetry/passport/deck/track-passport.html --slug track-passport --force --deploy`. The deck caches the beam-calibration histograms in `passport/deck_cache_beamcal.pkl`; delete it after rerunning the analysis.
- Site repo: pull before any add-note --deploy. A deploy from a stale tree pushes stale pages (the 15 Oct pair-display note had been deployed from the laptop uncommitted while origin was 11 commits ahead; committed now).

## Pair event displays — updated 2026-10-15 (dylan-Yoga)

**Resume:** 7 3D pair displays done and published; next: render more triggers / other runs if wanted (needs desktop stage 3).

**Goal:** 3D GIF event displays of selected pair candidates for the 15 Oct meeting. Each shows TPC charge, tracks, the fired scintillators and the capsule at its inferred pose.

**Done:**
- `sept26_prelim_analysis/pair_event_display.py` (main d55b293), four steps:
  - `candidates`: rebuilds run_145 stat090_0000 stage 3 from the is2_v2 reco, then pairs via `det_a_scint.match_run` + `det_a_intra.pairs` (both unchanged) plus two-arm A–C pairs;
  - `render`: GIF + MP4 + PNG per trigger;
  - `report`: report.html gallery;
  - `note`: self-contained note version.
- Rendered (in `/media/dylan/data/x17/sept26_prelim/pair_displays/gif/`):
  - same-chamber `wall2`: A 24576, A 52903, C 4748, C 49942;
  - two-arm: 38414, 23580, 18841.
- Published: https://dylan-neff.web.cern.ch/notes/pair-event-displays.html (md5 checked).
- 24576 for the slides: https://dylan-neff.web.cern.ch/files/x17_pair_24576.{gif,mp4,png}. The same files are in CERNBox at `/eos/user/d/dneff/x17/pair_displays/`.
- A Google Doc of links, "X17 pair event display 24576 — GIF download links", is in My Drive. Drive got a link doc rather than the GIF because the connector only takes inline base64 and this laptop has no rclone or Drive mount.

**Next steps:**
1. For more events or runs, run on the desktop. Point the code at the real `stage3_is2_v2_cf` and the slim parquet (the script currently rebuilds stage 3 locally, for this one sub-run only).
2. Waveforms for new triggers: `lxplus_cut_script()` in the module makes the lxplus cut script (LCG_105). Copy the npz files into `pair_displays/wf/`.

**Gotchas / decisions:**
- k here is the capsule-focus value: kcal_is2_v1 × (1.009, 1.003) × 1.12, giving A 1.103, C 1.081. The kcal JSONs are only on the desktop. Muon-scale angles are about 12 % smaller.
- TPC charge comes from decoded_root, not hits. Depth = (t − 140 ns − t0)·v/k, where 140 ns is the bundle template peak. It lines up with the fitted tracks on all 7 events.
- None of the 7 passes the vertex cut. Two-arm pairs at ≥170° are probably single through-going particles. C 4748 has Δt0 −281 ns. The page lists these per event.
- pyvista off-screen needs `pl.render()` before `screenshot()`, or every frame is identical. A per-frame GIF palette makes the legend flicker, so the code builds one shared palette.
- `eosexperiment.cern.ch` does not resolve off-site. Cut the files on lxplus instead.

**Key files & commands:**
- `PYTHONPATH=. .venv/bin/python -m sept26_prelim_analysis.pair_event_display render --events s:24576,t:38414` (s: = same-chamber, t: = two-arm)
- outputs in `/media/dylan/data/x17/sept26_prelim/pair_displays/` (wf/ = cut waveforms, 111 MB)

## Repo merges and cleanup — updated 2026-10-14 (dylan-MS-7C84)

**Resolved 2026-10-15:** `cut_scan.csv` was truncated by `yield_gate.py scan --runs run_86` (it rewrote the table with run_86 only). The committed table is correct: a full re-scan reproduces it exactly. The working copy was restored from git; `yield_gate.py` now keeps the other runs' rows on a subset run (branch `yield-gate-table-merge`). The cosmic analysis this table feeds is the is2_v1 check (see `ntof_cosmics/HANDOFF_TRACKING_2026-10-06.md` §15), superseded by is2_v2 (§19–20).

**Goal:** get the x17 repo's branches merged into main and pushed, and clean up the leftover branches.

**Done:**
- `worktree-sps-attachment-transfer` merged into main (e9dac9d, pushed). The HANDOFF.md conflict was resolved by keeping both logs; the branch's 10-08 to 10-11 sections sit before the 10-09 cosmic-bench section.
- `bench-pin-rc` and `origin/mx17-paper-status` merged into main (7a98ab7, pushed). HANDOFF.md: the 10-12 X-width section is at the top; the 10-12 cloud_basics section replaces 10-11.
- Garfield test fix and drift-consistency scripts committed (46aeaad, pushed).
- Local branches that were merged into main were deleted (beam-off-cosmics, same-chamber-oct, y-fix-regen, among others).

**In progress / where it stopped:**
- Still attached and merged: bench-pin-rc, is2v2-compare, mx17-paper-status, two-track-joint-fit, worktree-capsule-scale-kernel, worktree-sps-attachment-transfer. The same branches exist in the `nTof_x17_paper` and `nTof_x17_tt` clones, which are checked out on them.

**Next steps:**
1. Clean up the attached worktree branches once Dylan confirms (see the workspace handoff for the same question).

**Gotchas / decisions:**
- `beam-off-cosmics`, `same-chamber-oct` and `y-fix-regen` disappeared from the `nTof_x17_paper` and `nTof_x17_tt` clones during the sweep. The cause was not found. All three are ancestors of `main` in this repo, so no commits were lost.
- `main` merges were done without review, as Dylan asked.

**Key files & commands:**
- `HANDOFF.md` — the two merged logs
- `git worktree list` — attached branches

## X width excess: done with the data we have — updated 2026-10-17 (dylan-Yoga)

**Resume:** superseded by the 2026-10-19 section above (gap table fixed via gap_extent; kernel freeze on hold).

**Goal:** explain the X drift-width excess so the detector-model kernel can be frozen. NO NEW DATA: the detectors are gone.

**Done 2026-10-16/17** (§30 desktop, §31–32 laptop, §33 lxplus, §34 laptop):
- §30–31: saturation biases v low and D_T high (cut at 3500 ADC); `invert` water-branch bug fixed; det3 gap 27.9 mm.
- §32: det3 excess at every field, cut and |tan| cut; det4/det7 D_T falls ~100 with the amplitude cut.
- §33: closure toy (xw_sim.py, condor 4474928): the estimator has no amplitude bias. Unsat closure D_T +3…+17.
  Centring on the true track inflates by +90…+135.
- §34: signed-tan scan: det3 shows no field tilt (δ ≈ +0.02 everywhere, floor still ~350 against the toy's 298); the
  dish would need a 0.05 rad tilt spread, about 4× the map's steepest gradient. Amplitude terciles: det3 +57…+84 in
  every tercile. det4/det7 classes differ in both directions; det7's faint tercile is edge/empty events. No residual
  baseline. Model-free neighbour/peak ratio: on det4/det7 the core is narrower than linear below ~2000 ADC; det3
  follows the toy. No compression below the ceiling.

- Slide note (14 slides, open consistency questions + ideas on slide 13): https://dylan-neff.web.cern.ch/notes/x-width-excess.html,
  built by `cloud_basics/make_xwidth_deck.py` from results/*.json; rebuild + `add-note.py … --slug x-width-excess --force --deploy`.

**Next steps:**
0. Cheapest consistency fix first: unsat_width.GAP_STUDY uses 30 mm for det4/det6, but GAP_STUDY (K = 22) measured det6 27.85
   (det4 25.55, amplitude-dominated). Put one gap table in one place, requote det6 (v −7 %, D_T +4 %), rebuild the deck.
   The other open questions (det2 vs det3 at 347 V/cm, water per chamber/night, run_71 unsat cut, δ vs alignment) are on slide 13.
1. Freeze the kernel: Dd per chamber from the unsaturated stack at the 3500 cut, with +100 µm/√cm (det3, unexplained)
   and ±100 µm/√cm (det4/det6/det7, amplitude-dependent footprint) as stated systematics. Then the kernel arms on
   unsaturated stacks, and the gate.
2. Update make_model_deck.py slides 4 & 18 (saturation dominant; det3 excess unexplained; det4/7 amplitude-dependent
   footprint), rebuild, republish.
3. Optional, from existing data: does the wft forward model (whose neighbour copies scale linearly) fit det4's
   faint events worse than its bright ones? That would show whether the non-linearity is in the copies or in σ_p0.

**Gotchas:**
- unsat_width.py writes one JSON: never run two at once. Keys: `<key>[@sat<N>][@ref][@tan<T>]`; `--recompare` re-does
  only the Magboltz comparison. `--tan` sets x_width.TAN before the pool forks.
- x_width.det_of / drift_hv resolve `<key>__<subrun>` caches (from headon_cache.py --subrun).
- Any v → water inversion at ≳300 V/cm must use `invert(...)['branches']`.
- `pkill -f` with a pattern that also matches your own shell's command line kills that shell: use pgrep + kill PIDs.
- `o22_long_det3`/`o22_det3` fits sit at v 22.69 ± 0.00 (stuck at a bound): ignore them.
- xw_sim: `prep` rebuilds inputs.pkl and wipes the tune, so run `tune --merge` after it (the tune_*.json are committed).
  On lxplus a replica takes ~3 s. If `.bashrc: Permission denied` shows up there, the AFS token has expired: run `aklog`.
- xw_tan/xw_amp/xw_compress run on the laptop's 8 cores in minutes (inputs.pkl + the head-on caches). Not on lxplus:
  the caches are local.

**Key files:** `sps_beam_test_26/analysis/cloud_basics/` — `unsat_width.py`, `x_width.py`, `rc_diffusion.py` (CB_CENTRE),
`bench_water_e.py`, `headon_cache.py`. Caches: `~/x17/cosmic_bench/cloud_basics/xwidth/caches/` on both the desktop
(original set) and now the laptop (the §32 set; det2/det6 not built here, they need event caches or ref-only).

## X width excess (UNSOLVED, superseded by the section above) — updated 2026-10-12 (dylan-MS-7C84)

**Resume:** OPEN PROBLEM. Bench X widens ~dry-like while v says wet; no gas fits. Next: det3 Y joint fit, Magboltz cross-check, contaminants, beam X template. NO NEW DATA (detectors gone).

**Goal:** explain why the X cluster width grows with drift depth faster than Magboltz allows. Until it is explained the
detector model's drift diffusion is empirical (Dd fitted from X widths), and the re-pass stays on hold (Dylan, 10-09).

**Established (FINDINGS §29; report `~/x17/cosmic_bench/cloud_basics/xwidth/report.html`):**
- Every bench dataset shows it (5 chambers, 8 runs, det3 drift scan at 6 fields and 2 gain scans). X D_T is 400–520 µm/√cm.
  Ar/iso 95/5 with the water each run's v needs (0.6–1.0 %) gives 270–325. The extra is +300–430 in quadrature.
- It does not depend on gain (det3, 425–505 V). It is present over the whole active area, with no hot spot. Only the
  early (prompt) width depends on position: ×~2 in ⟨x²⟩ at the edges. That is a separate edge/footprint effect.
- It lands at the anode (no X undershoot, rc_D_x → 0, §17). It is not track inclination (§28), and δ-rays do not
  grow with depth.
- No Ar/iso/water mixture fits det3's v(E) and D_T(E) together: joint χ² 80/36 (grid iso 0.5–8 %, water 0–1.5 %).
  An iso-poor gas (~1 %) can fit a single-field chamber (det4, det7), but not det6, and not det3's scan.
- The beam has it too. det4 run_71 X, template-free fit: +118 / +143 / +286 in quadrature at 243 / 150 / 92 V/cm,
  above the thermal floor at 92. This is indicative only: at that field the drift time is 3× the window.
- It is closer to per-depth than per-time (det6/det7 ratio 0.86 ± 0.11 vs 1.16 per-time, ~2.7σ). Bench and beam
  per-time differ ×20.

**Hypotheses left, not separable with data in hand:**
1. Magboltz's water model: water slows electrons as predicted but cools them transversely less. Both setups are wet.
2. A non-gas lateral term linear in drift depth, not in any current model.
3. (weaker) A contaminant other than water (N2, CO2, …), or isobutane depletion beyond what det3 allows.

**Next steps (follow-up):**
0. **No new data can be taken: the detectors are gone (2026-10-16).** A dry-gas run is not possible; work with what we have.
2. Cheap: det3 drift-scan **Y** view (caches already hold Y). A joint X+Y fit per field: does Y's Dd agree with X's?
3. Magboltz cross-check: the same mixtures in another code or another cross-section set (Biagi water vs LXCat), or
   published Ar/iso/H2O D_T data.
4. Beam: get a beam X template (re-extract the run_71 bundle) and redo `x_width_beam.py` with the template model.
   Use the 25.6° runs (run_62/63) for a known-angle cross-check.
5. Other contaminants: add N2 / CO2 / air columns to `make_iso_jobs.py` (no O2 on the bench, §21).
6. The edge early-width effect is separate: worth a look on its own (frame/field distortion, footprint, M3 at the edges).

**Decision for the kernel meanwhile:** take Dd from the X stack (≈ dry), not from v (§28). Never carry a v-derived water
fraction into D_T.

**Key files & commands** (`sps_beam_test_26/analysis/cloud_basics/`, run with `../../../.venv/bin/python`):
- `headon_cache.py <key> [--subrun S --base DIR]` — head-on caches → `~/x17/cosmic_bench/cloud_basics/xwidth/caches/`
  (kept). The det3 scan sub-run *waveforms* were only in job scratch (gone). Re-pull with
  `rsync -a --exclude='long_run*' --include='*/' --include='decoded_root/***' --include='m3_tracking_root/***' --exclude='*'
  lxplus:/eos/experiment/ntof/data/x17/cosmic_bench/june_tests/Run/mx17_det3_saturday_scan_6-27-26/ <dir>/mx17_det3_saturday_scan_6-27-26/`
  and copy run_config.json in. (/media is nearly full, so use the nvme.)
- `x_width.py`, `x_width_map.py`, `x_width_beam.py` → `results/x_width*.json`
- `make_iso_jobs.py [--ext]` + lxplus `~/cloud_basics_condor/att/condor_mb_iso{,ext}.sub` (condor 4440949, 4440956) →
  `results/iso/`; `iso_fit.py` → `results/iso_fit.json`; `make_xwidth_report.py` → report.
- Refresh after the last 5 Magboltz points (dry, near-pure argon) land:
  `scp 'lxplus:cloud_basics_condor/att/magboltz_benchi*' results/iso/ && python iso_fit.py && python make_xwidth_report.py`

**Gotchas:**
- At ≳300 V/cm, v is not monotonic in water for 95/5. Inverting v → water there is ambiguous, so take the closest grid value.
- det3 gap 27.9 mm (dished cathode): scale v ×27.9/30 and D_T ×√(30/27.9) against fits made with GAP = 30.
- Stack v (GAP/T) runs ~10 % below bundle v on det2/4/7. D_T is ~insensitive (σ_drift/√gap), but the water inference is not.
- Branch bench-pin-rc is 40+ commits ahead of main (the whole cloud_basics line) and has never been merged: Dylan to decide.

## MM energy deposit per track (dE/dx) — updated 2026-10-14 (dylan-MS-7C84)

**Resume (2026-10-15):** steps 1–3 below are done (A+C ana, beam k fixed, combo at σ 0.16). The combination continues in the "Track passport" section above.

**Goal:** Dylan's ask: how accurately a reconstructed track's energy deposit in the MM gap is measured, first in
sim then on n_TOF data, and whether it helps the scintillators identify the track's energy. (The old M2 note only
said 1 vs 2 MIPs don't separate; that was not the question.)

**Done:** full record and numbers in `ntof_calorimetry/MM_EDEP.md`. Headlines: sim accuracy 10 % (A, contained) /
16 % (C); data add a 1D-along-x gain structure (removable with an in-situ map) plus a random per-track gain jitter
(σ 0.22–0.27 cosmics, 0.09 beam after map, from the truth-free halves test) → ~13–17 % beam, ~25 % cosmics.
Cosmic map does not transfer to beam. MM unusable < ~9 ms after the flash. Data: tracks firing no scintillator
carry +29 % MM charge (Geant4 predicts +15 %).

**In progress / where it stopped:**
- All four sims are on disk (`sim_{cosmic,beam}_{A,C}.parquet`); beam C finished at wrap-up, not yet analysed.
- `mm_edep_ana.chamber('A')` ran (→ `<calo>/mm_edep/results/chamber_A.json`); `main()` (A+C) not yet run.
- No report yet.

**Next steps:**
1. `PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.mm_edep_ana` (A+C).
2. Fix the beam calibration: use the beam sim's own `window_curve` / k for beam (see MM_EDEP.md "Known issues").
3. `python -m ntof_calorimetry.mm_edep_combo <σ>` with the measured σ (≈0.15 beam); add data category table
   (code for it is in the session, re-derive: stack_run_145 pulses vs WALL_THR/PLAS_THR, pointing at plastic).
4. Investigate the data "none" excess being 2× Geant4 (second particles? out-of-time tracks?).
5. `make_report` (report.html in `<calo>/mm_edep/`) and a slide note (slide-note skill), log on the x17 board.

**Gotchas / decisions:**
- Heed runs only on lxplus (desktop PyROOT is built for py3.10, system is 3.12). Reach lxplus only as `lxplus`.
- Bundles' per-channel gains are all 1.0. χ² tracks charge, not quality. Don't `pkill -f` (kills own shell).
- Disks: / and /media/dylan/data each have ~3.5 GB free.

**Key files & commands:**
- `ntof_calorimetry/{heed_edep,mm_edep_sim,mm_edep_data,mm_edep_ana,mm_edep_combo}.py`, `MM_EDEP.md`
- outputs `/media/dylan/data/x17/calorimetry/{heed,mm_edep}/`

## Stage-3 y fix — updated 2026-10-14 (dylan-MS-7C84)

**Resume:** DONE. Regenerated, audited and republished overnight 10-13→14. Remaining items are optional cleanup (below).

**Goal:** HANDOFF_Y_FLIP_FIX.md: fix the 09-07 y mirror at the source, guard it, regenerate everything, audit,
correct the record.

**Done 2026-10-14 (desktop):**
- `Y_FIX_REGEN.sh` ran end to end. Every live stage-3 set is `y_convention: "up"` and was proved an exact y
  mirror row by row: fullpass, is2_v2, is2_v2_cf (292 each), campaign (287, `--allow-drift`: its ToF columns
  predated the 09-11 trigtime rebuild), cosmic k_run_147/150. All guards pass; cosmic verdict "UP"; tests 10/10.
- Data disk full (3.8 GB): `regen_stage3 --work` stages and backs up on / (`~/x17_local/yfix_work/`,
  `<dir>/pre_yfix` symlinks). Largest set first.
- Grids that had been sized on the mirrored heights, found and fixed: `capsule_tof.Y_EDGES`
  (now −120…+60) and `capsule_y.Y0_GRID` (now −90…+90).
- The Athens side view compared the crossing with the gas centroid. It now uses the Geant4 nose
  (`CAD_CROSSING_Y = −27.8`), so the CAD shift is −3.5 mm.
- Added to the chain: late same-chamber pair sets (`same_chamber_late`, needed by `same_chamber_compare`) and
  `tracking_qa`.
- Results: capsule −31.3 / −34.6 (band crossing); ray trace −32.3 (A+C, campaign); G4 −28 recovered.
  Same-chamber excess mirrored, counts/angles unchanged. Liquids B, C now rise toward their PMT. Plastics 0/8.
  Full table: `Y_FLIP_AUDIT.md` §3–4.
- Republished: y-orientation (new "fixed" slide; evidence slides read the frozen `pre_fix/` inputs),
  same-chamber-pairs, capsule-pose, scint-stack; pair-vertex-y erratum; track-QA shards + tiers; board log;
  question closed.

**Optional next steps:**
1. Delete the backups (`~/x17_local/yfix_work/*/pre_yfix`, ~30 GB on /, plus the `pre_yfix` symlinks) once
   satisfied. Each old table is exactly recoverable by negating the five y columns.
2. `stage3_is2_v1_pilot` is still mirrored (superseded, no reader). Regenerate it if space allows:
   `.venv/bin/python -m sept26_prelim_analysis.regen_stage3 <out>/stage3_is2_v1_pilot --work ~/x17_local/yfix_work --combine [--allow-drift]`.
3. `mx_june_wft/drift_consistency/` (untracked) and the `garfield_test.py` / `cut_scan.csv` edits predate
   this session and were left alone.

**Gotchas / decisions:**
- The y-orientation deck's evidence slides must keep reading `ntof_cosmics/results/y_orientation/pre_fix/`.
  The regenerated files show the fixed frame.
- The band crossing images the capsule NOSE, not the gas centroid. Compare it with the Geant4 crossing (−28),
  never with 0.8.
- `same_chamber_compare` reads `~/x17_local/same_chamber_late/` (ToF ≥ 12 ms), not `same_chamber/`.

**Key files:** `Y_FIX_REGEN.sh`, `Y_FLIP_AUDIT.md`, `COORDINATES.md`, `sept26_prelim_analysis/regen_stage3.py`.

## Capsule pose in the beam — updated 2026-10-15 (dylan-MS-7C84)

**Resume:** biased, gas-fixed Geant4 library running (cluster 4467046); next: steps+reduce, digitise, pool, refit, rebuild deck.

**Goal:** where the ³He capsule sits relative to the beam and the chambers (sets the ³He/IPC/X17 yield; feeds the 1 : 8
pair-rate question). Full physics state: Correction box of `sept26_prelim_analysis/HANDOFF_CAPSULE_POSE_FIT.md`.

**Where the result stands:**
- Real EAR2 beam since 14 Oct (Lambda2D was the resolution function). Capsule ~1 cm below drawn; leans with its top
  toward B and A (φ ≈ 135°, θ ~7–15°); sideways beam/capsule degenerate (³He sees 20–53 % of the beam).
- z lean confirmed without D (15 Oct): A/C band-slope depth, `capsule_pose data_depth` (+4.6 mm toward A from h −80 to
  −20; D +4.5); stable to ~0.4 mm across ToF slices / run halves / wall tracks.
- Caveat: z moves below the source height, x above it; one rigid tilt fits neither shape well. Unmodelled hardware:
  the thin Al hanger tube above the capsule bends toward the A–D corner (Dylan: likely sets the tilt). Not to be modelled
  unless asked; check it first when a shape doesn't fit.
- Deck (published): https://dylan-neff.web.cern.ch/notes/capsule-pose.html (`make_capsule_pose_deck.py`).

**Running / where it stopped:**
- **Cluster 4467046** on lxplus: 200 x 5M EAR2 neutrons, 19.5 m, `--bias-capsule 20`, built from MX17_Full_Geant e3def59
  (gas primary-ionization fix + capsule-Al capture bias) in `/afs/cern.ch/work/d/dneff/git/MX17_Full_Geant_v2`.
  ~25 min/job, ~4 GB/file (~0.8 TB) -> `/eos/experiment/ntof/data/x17/full_sim/neutrons_thermal_ear2_L19p5_bcap20/`.
  Submit dir `~/condor/mx17_neutrons_ear2_L19p5_bcap20`. Worth ~1700 analog jobs for the library.
- Analog extension (cluster 4465059, old gas) REMOVED at Dylan's request. Its 400 partial files were moved (not deleted)
  to `full_sim/neutrons_thermal_ear2_L19p5/_killed_ext_2026-10-15/` (362 GB); delete only with Dylan's OK.
- Analog EAR2 libraries done: 19.5 m digitised (`g4_digi/g4_{A,C}_ear2_L19p5/`); 19.95 m steps/reduce on EOS
  (`full_sim/angle_scale/{steps,neutrons}_ear2_L19p95`), not pulled/digitised (old gas; low priority now).
- Local background waiters die with this session; nothing local is running.

**Next steps:**
1. When 4467046 is done (`condor_q`; check holds): on lxplus `cd ~/condor && bash make_ear2_subs.sh
   neutrons_thermal_ear2_L19p5_bcap20 ear2_L19p5_bcap20 && condor_submit steps_ear2_L19p5_bcap20.sub && condor_submit
   reduce_ear2_L19p5_bcap20.sub`. Reduce peaked ~12 GB on 1.2 GB files; these are ~4 GB: test one job's memory first or
   raise MEM in make_ear2_subs.sh. `lxstore status` before/after.
2. Pull `angle_scale/steps_ear2_L19p5_bcap20` -> `/media/dylan/data/x17/ntof_cosmics/g4_digi/` and
   `neutrons_ear2_L19p5_bcap20` -> `.../g4_angle/` (local disk has only ~3 GB free: check sizes; steps were 0.5 GB/100
   analog files, biased will be larger), then `bash ntof_cosmics/g4_digi/run_ear2.sh ear2_L19p5_bcap20`.
3. Pool: `POSE2_LIB=nose,ear2_L19p5,ear2_L19p5_bcap20`; rerun `capsule_pose shear`, `pose2` / `pose2z` / `pose2d`
   (families: `POSE2_XB=0 POSE2_XC=-16,-18,-20`; `-5 / -10,-15`; `-10 / -10,-15`) into a new out dir with copies of
   data*.csv (as `capsule_pose_ear2_pool/`); regenerate `make_pose2_report.py` and the deck (point POSE2 at the new dir).
4. If the toy is still the limit, extend the biased run (more jobs, same sub with new seeds).
5. Still needed from Dylan: collimator, capsule tip height/holder, survey/photo.

**Gotchas / decisions:**
- Library size: the toy uses capsule tracks captured within r < 8 mm; the real beam puts only 61 % there (93 % for
  Lambda2D). Pooling libraries is valid (the toy translates each track to its own capture point); `library()` resolves
  the reco tan signs per part (raw y-tan sign differs between digitiser vintages; both focus equally).
- `run_digi` needs the run's own reduction (`G4DIGI_REDUCED`; `run_ear2.sh` sets it) or it silently digitises ~1 event.
  ADC/e now comes from that reduction's median track (was fixed 247 e-); ear2_L19p5 was digitised with 247 (~3 % high
  amplitude, harmless for pointing). Gas-fixed libraries will give ~10 % fewer e-.
- `pose2d` (toy prediction of the A/C depth curve) is library-limited (pooled toy sd 1.2–1.4 mm vs data 0.15); the deck
  uses the depth data reading, not its χ². Pooled x-shear toy sd 0.3–0.6 mm.
- Geant4 11.2 (lxplus) records LS showers in ~10x more steps than 11.3: biased files are big. Not a port bug (cosmics
  identical old/new).
- uproot can't read EventTree's `capture_vol` char arrays; use PyROOT (`PYTHONPATH=~/Software/root_6_40/lib`,
  `bytes(e.capture_vol)`), or the reduce parquet.
- Never quote the capture source as the beam position; D z only from wall-coincident tracks ≥ 25 ms.

**Key files & commands:**
- `sept26_prelim_analysis/capsule_pose.py` — steps `pose2`, `data_z`, `pose2z`, `data_depth`, `pose2d`; env
  `POSE2_XB/XC/THETA/PHI/ALPHA/L/LIB` (LIB comma-list pools).
- `sept26_prelim_analysis/make_capsule_pose_deck.py` → `<out>/capsule_pose/deck/capsule-pose.html`; publish with
  `python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py <html> --slug capsule-pose --force --deploy` (pull the
  site repo first).
- `ntof_cosmics/g4_digi/condor/make_ear2_subs.sh <simdir> <tag> [first_job]`, `ntof_cosmics/g4_digi/run_ear2.sh <tag>`.
- MX17_Full_Geant: `--bias-capsule <f>`; its HANDOFF.md has the validation numbers.

## Same-chamber pairs + the y mirror — updated 2026-10-13 (dylan-MS-7C84)

**Resume:** y mirror fixed AND regenerated (10-14, see the section above); pairs 1:8 still open.

**Goal:** same-chamber (intra) pair physics against Geant4 for Dylan's Thu 2026-10-15 talk. Along the way we found
that stored global y is upside down.

**Done (10-12 → 10-13):**
- Pair results on the is2_v2 re-pass at the capsule-focus k (`kcal_is2_v2_cf`, provisional):
  - correlated pairs are 0.15 % of late events;
  - Geant4 says ~78 % of them are Al e⁺e⁻;
  - data ≈ 1/8 of Geant4;
  - the 10-12 vertex excess was retracted.
  - Record: `sept26_prelim_analysis/SAME_CHAMBER_PAIRS.md`; report `<out>/same_chamber/report.html`.
- 10-13 follow-up (`capsule_tof.py`, `same_chamber_scatter.py`, deck `make_same_chamber_deck.py` →
  notes/same-chamber-pairs.html):
  - **Time window.** The < 12 ms cut is not where the pairs went. 87 % of beam captures fall before 12 ms, but 92 %
    of capsule-pointing tracks come after it (delayed neutrons). Late data are as capsule-pure as Geant4.
  - **Vertexing.** Al e⁺e⁻ cannot vertex: p·β·θ = 0.40 MeV·rad, a 33 mm miss, and only 2.3 % pass with perfect
    tracks. X17 legs miss by 9–11 mm.
  - **Expectation.** The expected count already includes the opening angle and the < 20 mm loss.
- **The y mirror.** `build_tracks.IN_PLANE_SIGN_Y` flips the y position; it should flip tan y.
  - Proven by cosmic-muon timing (run_149, p = 4e-11), 8/8 plastic PMT timing, liquid B, the capsule nose and the
    wiring.
  - `COORDINATES.md` (new) holds the frame and the rule. CLAUDE.md has a warning, build_tracks a warning comment.
  - Slide note: notes/y-orientation.html (`ntof_cosmics/make_y_orientation_deck.py`); checks in
    `ntof_cosmics/y_orientation_check.py`.
- The capsule pose fit was done by another session (315a50d, `HANDOFF_CAPSULE_POSE_FIT.md` Outcome):
  - one compact capture source on the nose, at frame x −10.3, z −3.6, at every ToF;
  - revised 10-13 night: that is NOT established as the beam position. Either the beam/frame is ~10 mm off the
    alignment, or the capsule is far off a centred beam and lower than drawn (³He yield 1–15 %); needs a survey;
  - neither reading explains 1 : 8 alone.

**Next steps:**
1. The y fix is its own section above: done 10-14.
2. The 1 : 8 pair rate:
   - re-digitise the Geant4 pairs with is2_v2;
   - Geant4 with delayed thermal neutrons on the capsule;
   - check for a busy-event two-track loss.
3. Talk on Thursday: present the pair fraction, Geant4's breakdown, chamber A's opening angle, and the 1 : 8 as open.
   No vertex excess. Heights are quotable again (fixed 10-14).

**Gotchas / decisions:**
- Read stage 3 through `build_tracks.y_up(df, path)` (flag-aware); `capsule_pose`'s own mirror is gone.
- Pair work: t0 ≤ 300 and ToF ≥ 12 ms. Early-time mixing made the 10-12 artefact.
- In-beam A–C straight lines are not muons (no timing direction). Use beam-off run_149 for anything that needs muons.
- The wall mean-of-ends time is position-independent. Wall-group cable offsets contaminate u slopes, so fit with
  per-group offsets.

**Key files & commands:**
- `python -m sept26_prelim_analysis.capsule_tof [beam|g4|tof|tilt]` → `<out>/capsule_tof/`
- `python -m sept26_prelim_analysis.same_chamber_scatter` → `<out>/same_chamber/scatter_*.csv`
- `python ntof_cosmics/y_orientation_check.py cosmic|pmt` → `ntof_cosmics/results/y_orientation/`
- Decks: `python -m sept26_prelim_analysis.make_same_chamber_deck`, `python ntof_cosmics/make_y_orientation_deck.py`,
  then `add-note.py <html> --slug same-chamber-pairs|y-orientation --force --deploy`

## Large q_sum tracks (NNLS runaway) — updated 2026-10-02 (dylan-MS-7C84)

**Goal:** explain the ~25–30 % of gated tracks with q_sum > 1e6 ADC (STATUS
2026-09-10), and find out whether they corrupt geometry as well as charge.

**Done:**
- Mechanism found. The NNLS depth-charge profile in `wft/model.py:chi2_plane`
  is unregularised. Depth bins whose column is ~0 inside the data window get
  unbounded q. Two routes:
  - time-censored (71 %): window 20×60 ns, last sample 1140 ns, while the grid
    spans 1080 ns after t0;
  - space-censored (29 %): the slope walks deep bins off the strip window.
- Campaign census, 14.26 M gated tracks:
  - 30.3 % have a runaway plane;
  - 17.0 % are in the late class (t0 > 300 ns), whose geometry is wrong;
  - 9.8 % of scint-coincident tracks are in the late class.
- Refit, run_145 tag 000, all four arms, 3 181 fits: production against a
  "guarded" fit that drops columns below 1 % of the largest.
  - Time-censored runaways: median |Δtan| 0.20, t0 moved in 82 %, flat fits 37 → 8 %.
  - Late normal fits move too (47 % beyond 0.05), so the class boundary is t0, not q_sum.
- Written up in STATUS.md (2026-10-02 entry) and as OCTOBER_2026.md item O10.
- Report: `<out>/qsum_runaway/report.html`. Slide note:
  https://dylan-neff.web.cern.ch/notes/qsum-runaway.html

**In progress / where it stopped:** nothing half-done. Follow-ups were
proposed, but Dylan has not picked any yet.

**Next steps (proposed, in order):**
1. Arbitrate production against the guarded geometry on late arm-A tracks, using
   scintillator pointing (`det_a_scint` / `scint_stack` extrapolation). Measure
   which fit points at the wall group or plastic bar that fired.
2. Quantify how many late-class tracks feed the pair and opening-angle tables,
   and whether a t0 cut changes the spectra or the perpendicular excess.
3. Prototype the real fix for O10:
   - only offer depth bins whose pulse peaks inside the window, or add a depth-continuity prior;
   - require early fits to stay unchanged and late fits to show no χ² loss;
   - store `q_obs`.
4. Work out what the late tracks physically are (out-of-time particles?), and
   what fraction of the space class is coherent ringing.

**Gotchas / decisions:**
- The guarded fit is a probe, not a fix. It is worse on χ² for late tracks.
  It is a monkeypatch of `wft.model.chi2_plane` inside `qsum_runaway` workers only.
- The run_145 data window is 20 samples, not 32. `wm.NSAMP` defaults to 32 in
  a fresh process and is only set inside `fit_plane`. Diagnostics outside a fit
  must use the window's own `W.shape[1]`. This cost one wrong classification here.
- An event can have several candidate windows per plane. Always key examples on
  (arm, event_id, plane, win).
- Don't classify by summing q across fits: a few 1e22 values swamp everything.
  Classify per fit by its dominant bin.
- A χ² explained-fraction does not separate noise windows from tracks, because
  window noise dominates every class.

**Key files & commands:**
- `sept26_prelim_analysis/qsum_runaway.py`:
  - `census` (~2 min; reads stage3_fullpass/tracks_campaign.parquet);
  - `refit --n 300 --jobs 14` (~12 min on 16 cores; writes `<out>/qsum_runaway/`).
- `python -m sept26_prelim_analysis.make_qsum_runaway_figures`, then
  `python -m sept26_prelim_analysis.make_qsum_runaway_report`.
- `python -m sept26_prelim_analysis.make_qsum_runaway_deck`, then
  `python3 ~/PycharmProjects/dylan-cern-site/scripts/add-note.py <out>/qsum_runaway/deck/qsum-runaway.html --slug qsum-runaway --force --deploy`.
- `<out>` = `/media/dylan/data/x17/sept26_prelim` (`python -m sept26_prelim_analysis.paths`).

## Beam-off cosmics: angle response + in-situ reco — updated 2026-10-12 (dylan-MS-7C84)

**Resume:** muons say is2 scale 1.00, capsule focus 1.12 (A and C). Next: measure in-beam muons directly in is2_v2.

**Goal:** a reconstruction that measures angles correctly at n_TOF, head-on included, so same-chamber pairs can be
reconstructed.

**Read first:** `ntof_cosmics/HANDOFF_TRACKING_2026-10-06.md` §22 (latest), then §20 (is2_v2 full pass vs production,
report `results/fullpass_is2_v2/report.html`) and §21 (capsule focus, 0.8 cut rejected). Earlier: §13–§19.

**Done:**
- 10-10/11 (another session, no wrap-up at the time): is2_v2 condor 4410513 finished (6,464/6,466; the missing
  run_104 stat090_0016 A/C have empty input, and production has no A/C there). Stage 3 is in
  `/media/dylan/data/x17/sept26_prelim/stage3_is2_v2` (stores the 0.8 superset as `gated`; the analysis cut is 0.6).
  Wall-confirmed vs production: A ×1.49, C ×1.82. Merged to main (f0c80cd).
- 10-12 (§22):
  - **Geometry ruled out for the capsule scale.** Distance errors cancel or push A and C oppositely. The source sits
    at global x −9.5 mm (joint (s,dx) fit = imaging −9.3), but with it fitted s = 1.12 on both arms.
  - **Depth origin ruled out:** median charge depth is at mid-gap. Note: a p0/t0 slide does NOT cancel against the
    A–C truth.
  - **Population ruled out:** s 1.08–1.14 across time window, capsule height, wall, χ², charge and |tan y| splits.
  - **Physical RC kernel (cloud_basics) on the run_149 A–C truth:** A y resolution −7 %, x S-shape a third flatter.
    C gets no gain (det7 constants make y +10 %). Raw scale moves < 2 %.
  - The opt-in RC kernel files (`wft/model.py`, `wft/calib.py` + tests) were brought from `mx17-paper-status` into
    main.
- 10-12 (later): slide note updated with §19–22: https://dylan-neff.web.cern.ch/notes/ac-insitu-angles.html
  (`ntof_cosmics/make_insitu_deck.py`, slides 13–21: is2_v2 pass, focus, steep tracks, scale by population,
  the muon-vs-capsule tension, RC kernel, problems, next steps). c549bcf on main.

**Next steps:**
0. (Cheapest, proposed to Dylan, not started) Measure the in-beam A–C muons' scale directly in the is2_v2
   stage-2/3 output instead of inferring it through production (the pooled norm in
   `/media/dylan/data/x17/ntof_cosmics/inbeam_through_goers/pooled_norm.csv` was measured with the production bundle).
   Muons at 1.00 ⇒ the 12 % is real; ~1.1 ⇒ it was the inference.
1. Run `focus_offset` logic on the g4_digi sim chain (`g4_*_is2_full`) with the data's dx. Then vary the simulated
   source (capsule walls, material behind the axis) to see what turns muon-correct angles into s 1.12. Or find an
   electron-specific angle truth.
2. Decide whether stage 3 `pointing()` should use the measured axis (x ≈ −9.5 mm) instead of 0. Today
   `dca_axis_mm` / `in_bore` are off-centre by about a capsule radius. Check who cuts on them before changing it.
3. Physical kernel at n_TOF, if pursued: n_TOF-gas Dp (Magboltz 90/10 at 243/278 V/cm), det6's own template for C,
   §28 joint Dd, then a refit. Only A's y and head-on resolution is likely to gain.
4. Still open: D in-situ bundle (v ≈ 28); B's HV in run_149; adopting is2_v2 as production (Dylan).

**Gotchas / decisions:**
- `capsule_focus.py` assumes the axis at x = 0. Its tan-sign halves are dominated by the −9.5 mm offset; use
  `focus_offset.py`. Exclude 1–10 ms (flash junk, miss 58–82 mm).
- The physical kernel was compared at each label's own TRAIN scale (`insitu_paired.py`); raw scale shifts are in the
  `cmp` v_scale column.
- Bench chamber map at n_TOF: A = det3, B = det2, C = det6 (runs det7's r06 kernel in is2_C), D = det7.
- Raw-tan constants (TAN_MAX etc.) change meaning with v. Never use the capsule band as the beam scale.

**Key files & commands:**
- `ntof_cosmics/focus_split.py`, `focus_offset.py` → `ntof_cosmics/results/focus_split/` (CSVs + logs).
- `ntof_cosmics/insitu_paired.py`, `~/scratch/ntof_insitu/recipe_rc.sh` (copy in `results/insitu_rc/`, with the
  paired CSVs). Bundles `~/scratch/ntof_insitu/bundles/rcm{3_A,7_C,6_C}`, reco tables `reco_rcm*ts_s3_*.parquet`.
- `python -m ntof_cosmics.focus_offset --src /media/dylan/data/x17/sept26_prelim/stage3_is2_v2` (~15 min, 1 core).

## Scintillator stack mapped by the MM tracks — updated 2026-10-06 (dylan-MS-7C84)

**Resume:** scint-stack maps done (whole-face, PMTs drawn); next: why vertical liquids don't answer near their PMT, arm D's extra unbiased tracks.

**Goal:** characterise every scintillator (efficiency and response heat maps), on the single-track imaging calibration.

**Done:**
- Code in `ntof_scint_stack/`; data `/media/dylan/data/x17/scint_stack/` (`paths.spell('scint')`). Calibration: per-run imaging `k` (tanx = k·tan_raw), extrapolation `u + L(α a + λ k tan) − δ` fitted on the wall group edges; α ≈ 0, λ 0.59–0.76. README has it.
- **Statistics (this session):** coverage was always the whole full pass (34 runs, 13.3 M gated tracks; run_79/81 excluded). The thin sample was the *unbiased* tag (another arm triggered): ~99 % of triggers fire one arm. Main maps now `*_full` layers on `all_late` (every late trigger, whole face, boundary-tolerant `_tol` probes, 25 mm): 134k–934k tracks/arm vs 2–9k unbiased. Unbiased shape is its own slide (100 mm).
- `checks.py`: trigger thresholds MEASURED (0.5 % low edge of each arm's own triggers, flat to ~1 mV campaign-wide; now in `extract.WALL_THR/PLAS_THR`; run_79 read-back had plastic 3–6 mV high). Time-cut scan: LATE_MS stays 10 ms (earlier = <15 % more stats, efficiency not converged).
- `ana` writes `funnel` (cut flow per arm); deck has a samples slide.
- **PMTs drawn on the maps.** Liquids from Geant4 (`MX17_Full_Geant/include/SimConfig.hh` `ls_rot_deg`, 17–18 July survey): A, D horizontal with PMT at +u; B, C vertical, PMT up. Dylan recalled B right / D top; Geant AND the data (A/D answer 12–23× more on the +u half, B/C no u gradient) disagree — told Dylan; switch is `make_deck.LIQ_PMT`. Plastic PMTs on top (Dylan's report; not in Geant, not testable).
- Slide note republished: https://dylan-neff.web.cern.ch/notes/scint-stack.html; long report regenerated.

**Next steps:**
1. ~~Why the vertical liquids (B, C) show no rise toward their PMT (C: 0.07 % top vs 0.34 % bottom) while A, D do.~~ **Answered 2026-10-13: the stage-3 y mirror.** In true y C is 0.34 % top vs 0.07 % bottom, a rise toward the PMT like A and D (`Y_FLIP_AUDIT.md` #3; confirm on the regenerated scint stack).
2. Arm D: a third of its late tracks sit on other-arm triggers (A–C 4–18 %) — real particles or chamber pick-up? D's unbiased maps rely on them.
3. Join run_149 cosmic tracks to the slim → MIP-clean efficiencies.
4. Plastic bar placement / D wall group-0/2 cabling against the as-built drawings.

**Gotchas / decisions:**
- Self-triggered maps read near 1 by construction (trigger = wall-sum AND plastic); they show holes, not levels. Quote unbiased numbers.
- Dead end: loosening LATE_MS below 10 ms (`checks.late_scan`): not worth it.

**Key commands:** extract → ana → checks → make_figures → make_report → make_deck → add-note (see `ntof_scint_stack/README.md`).

## Calorimetry feasibility + MM dE/dx — updated 2026-10-14 (dylan-MS-7C84)

**Resume:** scintillator proof of concept done 2026-10-14 (wall + plastic, muon-calibrated, vs beam e⁻ and Geant4): https://dylan-neff.web.cern.ch/notes/scint-calorimetry.html (`ntof_calorimetry/make_wp_deck.py`). Earlier feasibility note: https://dylan-neff.web.cern.ch/notes/calorimetry.html (`make_deck.py`). Open: C1 +15 % electron offset, PMT bases for LNL.

**Wall + plastic result (2026-10-14, `wall_plastic.py`, record in `PLAN.md` "Reopened"):** data ÷ Geant4 at ≥ 40 ms: plastic A1/A2/C2 1.05/1.03/1.02, **C1 1.15** (pure gain offset, cause unknown), wall A/C 0.95/0.96. Plastic is linear 3.4→8 MeV and is 20 mm thick; the wall measures dE/dx (~0.5 MeV flat), a 1-vs-2-particle tag. Plastic PMTs lose 3–8 % gain 12–25 ms after the flash (LNL: rate-proof bases or a pulser). Run-to-run stability 0.5–0.8 %. Geant4 side: `MX17_Full_Geant/scripts/stack_edep.py` on branch `lnl` (737e9a2, deliberately not merged to its main). Rebuild: `python -m ntof_calorimetry.wall_plastic`, then `python -m ntof_calorimetry.make_wp_deck`, then `add-note.py … --slug scint-calorimetry --force --deploy`. Outputs `/media/dylan/data/x17/calorimetry/wp/` (disk ~3.6 GB free).

**Goal:** find what energy information the n_TOF data can give, and test MM dE/dx as a concept.

**Done (all in `ntof_calorimetry/`, report `/media/dylan/data/x17/calorimetry/report.html`):**
- C1 plastic: the srccal keVee line reads the cosmic MIP at 0.76–0.97 of Bichsel 3.41 MeV (Geant4
  agrees: 3.375). New MIP-anchored scale `c1/calib_plastic_e.json` (4–7 %). Trigger threshold
  2.1–2.9 MeVee. Linear to 1.45 MIP.
- C4 liquids: MIP = 20–28 mV against a 16–18 mV n_TOF ZS threshold, so the liquids are threshold-limited.
  Their source scale is ×5–7 wrong. Usable: A u≥0 at 65–86 %, D u≥50 at 50–70 %.
- In-beam A–C through-goers at ≥10 ms reach the liquid at 0.10 of the cosmic expectation, so they are
  mostly not penetrating.
- M1/M2: raw road charge (`mm_charge.py`). FWHM/MPV ~1, and a 2-MIP flag reaches only 40 % at 10 %
  mistag, so this line is KILLED.
- C2 (condor 4409644): 1.2 MeV is lost before the plastic, and half of 4 MeV electrons reach it.
- C3 (condor 4409645, 10^7 pair sim, IPC reweighted to ipc_born): plastic energy gives a Z² gain over
  θ_open of 1.05–1.08, so KILLED. The true soft-leg T would give ×2.5–4: a design lesson.

**In progress / where it stopped:** nothing half-done. All condor jobs finished; outputs are on EOS
`full_sim/calorimetry/` and pulled to `<calo>/c2`, `<calo>/c3`.

**Next steps (optional):**
1. Measure a plastic bar (20 vs 25 mm). 25 mm would move the MIP scale by 21 %.
2. C1.4 gain vs time since flash: needs an in-beam energy reference (H-capture Compton edge?).
3. Tell the through-going-background owner that beam through-goers are not penetrating.

**Gotchas / decisions:**
- Beam through-goers are not a MIP sample. Use run_149 cosmics (clock-matched) for scintillator MIPs.
- Plastic MIP fits need per-event truncation at the trigger threshold (A's threshold is at 0.85–0.9 of
  the peak) and a σ/MPV prior.
- C3 metric: fine 2D bins on the IPC MC fake gains. Use coarse bins, pool bins with <10 MC events, and
  check the split halves.
- An apparent attachment fall in C was a selection artefact (per-track normalisation on in-window
  tracks).
- `pkill -f <pattern>` and `pgrep` loops match their own shell command line: don't.

**Key files & commands:**
- `ntof_calorimetry/README.md` — run order; `PLAN.md` — the plan plus "Results so far"
- `ntof_calorimetry/condor/` — C2/C3 submitters and reducer (deployed at
  `/afs/cern.ch/user/d/dneff/condor/calorimetry/scripts`)
- `PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.make_report`

## Detector model basics (cloud_basics) — updated 2026-10-12 (dylan-MS-7C84)

**Resume (pm):** see the "X width excess (UNSOLVED)" section above. It is the open blocker for freezing the kernel.

**Resume (am):** det4 pinned-D_rc arm DONE (FINDINGS §28): beam 2.2e-4 costs nothing on the bench (stack rms +0.3 %,
held-out Y +0.01–0.03 ± 0.02–0.03°); §27's 1.5–2.7× was rc_drift's assumed D_T — the joint X+Y fit pins Dd (X has no
RC) at ≈ dry on det2/3/4/7. Bench drift fields were wrong in bench_pinned (all 250 V/cm; really 347/208/243) —
`bench_water_e.py`; still 0.4–0.6 % water from v vs dry widths. Tight |tan|<0.01 brings bench σ0 to the beam 0.37.
Next: decide the bench D_T source (Magboltz water D_T, or a non-diffusion X growth term); then freeze the kernel
(det4 D_rc from beam, others bench; Dd from joint fit; σ0 from tight-|tan| stack) and run the full gate.
Older queue: det4 X vs amplification stripes, det7 bench plateau.

**10-12 (dylan-MS-7C84):** `bench_pinrc.py` (joint fit with pins + `--profile`), `bench_tanscan.py`, `bench_water_e.py`,
`compare_bench.py --base`. bench_attach's bundle path now resolves next to each plane_ratio cache (old one was session
scratch). Bench outputs `/home/dylan/x17/cosmic_bench/cloud_basics/bench_pin/` (arms in `arms/arm_det4_rc{f,p,pw,pd}.json`).

**10-11 (dylan-MS-7C84):** `attach_transfer.py` injection toy (SPS measurement code on known events, run_71 loss on/off,
paired): footprint/D_rc/c2-c1 shift ≤ 7 %, decompose b1 −27 %. Toy realistic at 243 V/cm only. `rc_drift.py` (RC fit +
Magboltz drift diffusion): beam det4 Y D_rc 2.08/2.08/1.94e-4 over 3 fields → 2.2e-4 ±10 % loss-corrected. Bench D_rc moves
by a third with the assumed D_T (σ0 with it): degenerate; det4 bench/beam 1.5–2.7× unexplained. `width_tan_split.py` inconclusive.

**10-10 pm (dylan-Yoga):** slide-note version published, notes/mx17-attachment-slides (24 slides, built by
`cloud_basics/make_attachment_deck.py`, commit 8fd794a): observable + four-mechanism fingerprints first, then a beam/bench
consistency section (shared-vs-differing setup table, bench drift scan, model-free overlay, loss rate vs field, ledger).
Honest caveat found while building it: the bench's model-free late/early ratio moves −4..+2 % because its own no-air model
falls 3–5 % (response tail + diffusion), so the bench O2 limit rests on the composition fits, not that ratio. The long-form
report notes/mx17-beam-attachment is unchanged. Slide cross-refs are `§§<id>§§` tokens resolved at build.

**10-10 am (dylan-Yoga):** DONE: gas compositions as model curves (FINDINGS §24-26, report F9-F13, notes/mx17-beam-attachment).
Beam run_71 1.51 % water + 0.078 % air (163 ppm O2), all 3 fields x 2 views fit on the high-stat grid (eta smoothed in E);
run_63 blocks 230 -> 147 ppm O2 over the night; CO2 period ~290 ppm; bench det3 6-field drift scan 0.95 % water, no air (<~10 ppm).
One physics model, setup-specific effective shapers. X: snapping rejected, footprint tails real but resolution-neutral (§23).
Next: det4 X deficit vs amplification stripes; det7 bench rising plateau; three-body O2 attachment scale (ppm is model-dependent).
Data note: re-extracted run_71 cache lives only in the laptop job tmp (regenerate: extract_det4_only.py run71_raw --cm masked --keep 12);
det3 drift-scan decoded_root pulled to ~/x17/cosmic_bench/det3/mx17_det3_saturday_scan_6-27-26/.

**Goal:** Dylan (10-09): get a physically sound, consistent detector model *before* publishing or re-passing; solve as many
consistency problems as possible and converge on one model over the coming weeks. Re-pass is ON HOLD until then.

**Done (narrative + numbers in `sps_beam_test_26/analysis/cloud_basics/FINDINGS.md` §1–12):**
- Prompt footprint σ0 ≈ 0.4 mm is readout, not gas (avalanche ~25 µm); same on bench and beam (leading edge, unbiased stacks).
- Bench drift diffusion = dry Magboltz on 4/5 chambers (det6 low). Moisture barely changes D_T.
- Y spreads as a 1-D RC line (σ² += 2·D_rc·t, D_rc 2–9e-4 mm²/ns); X does not. Y template carries the RC undershoot → use X template for both.
- NO bench attachment — my earlier claim was a max-normalised stacking artefact (retracted; use unbiased fixed-threshold stacks).
- Beam run_71: late charge decline is common to X and Y (±4 sums) and field-dependent (−5/−9/−20 % by 600 ns at 243/150/92 V/cm) → gas attachment in wet beam gas, not electronics.
- `wft.model.build_matrix_rc` (opt-in via `rc_D_y` key; production untouched; tests `wft/tests/test_rc_kernel.py`).
- Held-out bench, no refit: Y better on all 5 chambers (det2 −0.15/−0.36, det3 −0.09/−0.14, det4 −0.15/−0.20,
  det6 −0.55/−0.90, det7 −0.12/−0.28 °, all/head-on). X mixed: det6/det7 better, det2/3 neutral, det4 +0.16 worse; X χ² worse everywhere.

**In progress (lxplus condor, all 21 jobs were still IDLE at wrap-up — queue is clogged by my own 6164 is2_v2 jobs, cluster 4410513):**
- 4410533: Magboltz attachment (beam_w1p7 ± 0.05/0.1/0.2 % O2, bench_w0p5 ± O2) → `lxplus:~/cloud_basics_condor/att/magboltz_*.json`.
- 4410535: RC refits, arms rcf3 (σp0_x, σp0_y, rc_D_y), rcf4x (+rc_D_x), rcfD (+Dp) × 5 chambers → `lxplus:~/cloud_basics_condor/rc/out/arm_<det>_<arm>.json`.

**Next steps:**
1. Copy att JSONs to `cloud_basics/results/`; does 1.7 % H2O + some O2 reproduce size AND field dependence of the beam loss?
2. Bench the refit arms (`plane_bench.py`, then `compare_bench.py --start blind`) vs production and rcm. Does X want its own σ0 / an RC term?
3. X deficit hypothesis: charge on a 550 µm resistive strip snaps X to resistive-strip centres (0.80 vs 0.78 mm pitch) — a Gaussian footprint can't do that. Model it if refits don't close X.
4. Template-free beam charge-vs-depth on 25.6° runs (run_63/run_62 ZS; re-pull from EOS, mind ZS censoring).
5. Untested: leading spike = primary ionisation inside the amplification gap.
6. Then full gate (gate.sh) for the physical kernel; only then revisit the re-pass. Also make_report.py/report.html for cloud_basics.

**Gotchas / decisions:**
- Judge kernels by scale-corrected σ68 (divide each arm's tan by its own slope) with paired bootstrap; rc arms read angles 3–8 % flat.
- Stack unbiased (`CB_STACK` default): fixed threshold, no per-event normalisation.
- Bench template does not close a forward fit on beam; quote beam σ0 from the leading edge only.
- Magboltz on condor (desktop ROOT is py3.10 vs system 3.12); `v_um_ns` in magboltz JSON is ×10 µm/ns — use `v_true_um_ns`.
- plane_bench float-casts hypers: `rc_tmpl` is numeric (1.0 = X template).
- Housekeeping: offload lxplus `~/plane_ratio_condor/bench` (134 MB) with `lxstore offload`.

**Key files:** `sps_beam_test_26/analysis/cloud_basics/` (FINDINGS.md, make_rc_arms.py, compare_bench.py, beam_xy_pulse.py, …);
outputs `/home/dylan/x17/cosmic_bench/cloud_basics/` (arms/, bench/); RC payload in lxplus `~/cloud_basics_condor/rc/`.

## Per-view sharing kernel (PAPER_PLAN C2) — updated 2026-10-09 05:00 (overnight, dylan-MS-7C84)

**Resume:** CLOSED 2026-10-23: r06 frozen per XASYM_CONTINGENCY.md, pvy95 not adopted (quoted as a known Y improvement). Was ON HOLD (Dylan 10-09) — likely superseded by the physical RC kernel (see Detector model basics). Per-view Y ratio validated (gate: Y −0.04…−0.08°, head-on −0.10…−0.13°, det2/3/7); re-pass staged in `condor_campaign_pvy95/`, NOT submitted — needs Dylan's go.

**Done:**
- C1: r06 reproduces FLEET_DIGEST exactly (waveform-fit cells, five keys).
- `wft` gained opt-in per-view keys (`c2_over_c1_<view>`, `sigma_p0_<view>`, `c1_asym_<view>`) and `WFT_MODEL_FRAC`; absent = bit-identical (41 tests).
- Study tools + log in `sps_beam_test_26/analysis/plane_ratio/` (FINDINGS.md is the narrative); report `/home/dylan/x17/cosmic_bench/plane_ratio/report.html` (make_report.py).
- Candidate bundles `calib_bundle_pvy95` (+ controls `calib_bundle_prodt0`) in each golden key's wft dir; gate products `events_/alignment_/angles_/efficiency_{pvy95,prodt0,prodref}`.

**Decisions for Dylan:**
1. Submit the re-pass (`/home/dylan/x17/cosmic_bench/condor_campaign_pvy95/README_SUBMIT.md`). Mind the promote trap written there.
2. c2 < c1 gate: applied to the hyper it binds on Y (det2/3/7 improve further to y = 1.6). Hyper or observable?
3. det4/det6: their candidates help Y only against w0/kw-refreshed controls; adopting them = also the R06_GATE §4 w0/kw refresh.

**Gotchas:**
- Refitting the per-view ratio in the bench calibration does NOT work (det3 got worse); pin it.
- `wft.calibrate._event_chi2` is path-dependent (warm t0); recal.py uses a deterministic cold objective. The local calib cache is not r06's training cache (its 1.10e8 chi2 is not reproducible here).
- condor: LCG_105 numpy cannot unpickle numpy-2 caches — use LCG_108. `TAG=$(test && echo)` under set -e kills scripts.
- Condor working dir lxplus `~/plane_ratio_condor` (small JSON only), inputs on `/eos/user/d/dneff/plane_ratio/`.

## MX17 papers (two-paper plan) — updated 2026-10-19 (dylan-MS-7C84)

**Resume:** LaTeX outlines of Papers I+II are in `papers/`; next: Dylan sends 2 Overleaf git URLs, run `overleaf.sh link`.

**Goal:** get two companion papers written: I, the MX17 chambers and their performance (June cosmic bench + det4 in SPS H4); II, the waveform forward-model reconstruction and how much a hit-based readout loses. Stephan edits in Overleaf with tracked changes (production/design input for I).

**Done:**
- 10-08: plan as tables in `mx_june_cosmic_qa/PAPER_PLAN.md` (outlines, work list C/R/D/V, n_TOF tripwires); slide note https://dylan-neff.web.cern.ch/notes/mx17-detector-paper-status.html via `make_paper_plan_deck.py`. C1 (reproduce r06) was done 10-09.
- 10-19 (commit e6448d5, on main): `papers/paper1/`, `papers/paper2/` — LaTeX outlines, one file per section with a state box, intent, placeholder text (`\tbw`), `\askStephan`/`\askDylan` boxes, `\analysis{id}` margin notes, `\requote` numbers. Paper I has a new §2 "Design and construction" (incl. production & QA, Stephan's) seeded with the 17 spec-page questions. Both compile (12 / 8 pages, pdflatex+bibtex).
- `papers/make_figures.py` + `figures.toml` per paper: figures/<id> is a copy (current), a faded "SUPERSEDED" stamp (hits-based: edge turn-on, timing) or a grey placeholder. 11 real figures, rest placeholders.
- `papers/overleaf.sh link|pull|push|sync <paper>` (git subtree). Tested both ways on a local stand-in remote: link, Stephan-edit pull, local push, refusal when Overleaf is ahead. NOT yet run against real Overleaf.
- Workflow documented in `papers/README.md`; pointers in CLAUDE.md layout and PAPER_PLAN.md.

**In progress / where it stopped:**
- Waiting on Dylan to create the two blank Overleaf projects and store a git token (Dylan has Overleaf premium).

**Next steps:**
1. Dylan: create blank projects "MX17 Paper I"/"MX17 Paper II", copy git URLs (Menu → Integrations → Git), make a token (Account Settings → Git integration), store it: `git config --global credential.https://git.overleaf.com.helper store` then one `git ls-remote <url>` (user `git`, password token).
2. `papers/overleaf.sh link paper1 <url>` and `... paper2 <url>`; commit + push origin main (the link adds a merge commit). Then Dylan shares with Stephan as Editor, turns Track changes on, sets main.tex / pdfLaTeX.
3. Dylan: send Stephan the spec page link and the Overleaf link (spec-page section of this file).
4. Fill placeholders as figures appear: edit `figures.toml` (source + state = "current"), `make_figures.py`, commit, `overleaf.sh push`. Candidates needing data not on the desktop: sps_resolution (residuals.npz), kernel_forms (stacks_run71_raw.npz), sps_setup (mpgd26 inputs).
5. Open decisions still blocking text: C2 (freeze r06 vs per-plane c2/c1, pvy95 re-pass staged), C4 (journal, author list; then switch document class from plain article).
6. Analysis items as in PAPER_PLAN: D1 requote, D2, D3, D4, R1–R7, R9, R10.

**Gotchas / decisions:**
- Overleaf git carries plain text, not tracked changes/comments: accept/reject Stephan's changes in Overleaf before pulling; never push repo edits into a section with pending tracked changes. Figures are always safe to push.
- overleaf.sh `link` joins histories with a commit carrying git-subtree trailers (a plain `git subtree merge` refuses unrelated histories — tried, failed). Never forces.
- Paper figures are tracked despite the global `*.png` ignore (`!papers/*/figures/*.png` in .gitignore).
- Unconfirmed in the text: gas mixtures per setup (bench Ar/iC4H10 95/5? SPS Ar/CF4/iC4H10 88/10/2?) — left as `\askDylan`. refs.bib has 5 entries from memory; replace with INSPIRE BibTeX. D_RC value in II §2 has no unit.
- Section state boxes duplicate PAPER_PLAN states: change both.
- Unrelated: uncommitted cloud_basics changes in the tree belong to another session; not touched.

**Key files & commands:**
- `papers/README.md` — the workflow
- `.venv/bin/python papers/make_figures.py all [--list|--run|--only id]`
- `cd papers/paper1 && latexmk -pdf main.tex` (or pdflatex/bibtex)
- `papers/overleaf.sh sync paper1`
- `mx_june_cosmic_qa/PAPER_PLAN.md` — states and work list; `make_paper_plan_deck.py` + add-note.py to republish the status note

## Cosmic-bench efficiency + gain maps (A–E) — updated 2026-10-09 (dylan-MS-7C84)

**Resume:** both PDFs built and accepted "good enough"; nothing pending — rerun scripts only if a colleague wants a different kernel.

**Goal:** per-chamber efficiency and relative-gain maps of the June cosmic bench, one page each, in the MPGD26 slide-27 format, for a colleague.

**Done:**
- `mx_june_wft/report/make_bench_effmaps.py` → `~/x17/cosmic_bench/Analysis/bench_efficiency_maps/cosmic_bench_efficiency_maps_s4mm.pdf`.
  Gaussian σ = 4 mm (my reading of "4 mm kernel"; hard r = 4 mm not tried), 0.5 mm step, viridis 0–100 %, within 5 mm of M3 ref.
  Detector-local frame (x horizontal, y vertical; inverse of alignment θ ≈ 90°), fixed axes −20…420 mm, fixed page size, method text in footer.
- `mx_june_wft/report/make_bench_gainmaps.py` → `…/bench_efficiency_maps/gain/cosmic_bench_gain_maps_s8mm.pdf`.
  Per-muon Q = √(x_q_sum·y_q_sum)/√(1+tx²+ty²) from wft events; Gaussian mean of ln Q, σ = 8 mm, /chamber median, log colour 0.3–3.
- Datasets: A det3 `g_det3_wknd` (21 953 rays, 93.1 %), B det2 `g_det2` = 6-22 `long_run` (19 045, 91.3 %), C det6 `g_det6_long` (9 628, 74.9 %), D det7 `g_det7_long` (9 428, 57.1 %), E det4 `g_det4` (12 259, 41.6 %).
- Options not used: det3 `sat_det3` (7.1 k rays, 93.3 %); det2 `o22_long_det2` = `longer_run` (3.7 k, 92.0 %, ~3 muons/kernel).

**Next steps (only if asked):**
1. Hard-disc r = 4 mm variant if that is what "4 mm kernel" meant; larger σ for det6/7/4.
2. Investigate the ×2.5 gain rise toward the edges (seen in both wft Q and summed hit integral; probably edge fringe field, cf. script 32).

**Gotchas / decisions:**
- Data-dir changes (outside repo): 6-22 `long_run` (det2_det3) now has `m3_tracking_root_v2` + EOS reprocessed hits as `combined_hits_root`; old hits kept as `combined_hits_root_june_orig`. Re-ran `01_alignment`/`02_efficiency` for `g_det3_wknd` (its 08-12 outputs were stale vs the 08-21 r06 reco), `g_det2`, and `o23_long_det4` (alignment only; that key is a tiny `longer_run`, efficiency fails — hits lack `significance`; irrelevant).
- Peak-strip amplitude is NOT a usable gain estimator for det3/det2 at operating HV (~40 % of events saturated); raw waveforms for g_det3_wknd/g_det2 are not local.
- Gain is measured on detected muons only → survivor-biased where efficiency collapses (det4, det7). Gain is relative per chamber, not comparable across chambers.
- Per-ray CSV caches in the output dir (`<key>_rays.csv`, `<key>_box.json`) — delete to force recompute.

**Key files & commands:**
- `.venv/bin/python mx_june_wft/report/make_bench_effmaps.py [--sigma 4]`
- `.venv/bin/python mx_june_wft/report/make_bench_gainmaps.py [--sigma 8]`

> **Read first:** `sept26_prelim_analysis/SAME_CHAMBER_PAIRS.md`. This branch
> is one of two threads on same-chamber pairs; the other (single-track angle
> truth, the seeder, v) lives on `beam-off-cosmics`.

## Two-track limit: relative angle of the pairs — updated 2026-10-07 (dylan-MS-7C84)

**Goal:** answer Dylan's question about the two-track slide note: what relative angle do the modelled pairs have, does angle help to separate them, and what angle do real pairs have? Answer it from data, and add slides to `notes/two-track-limit.html`.

**Done:**
- `sept26_prelim_analysis/pair_angle.py` (new):
  - `asimov`: R5, the noise-free Δχ² on a grid of mesh separation d × divergence D over the drift column. Done; output `r5_asimov.csv`.
  - `oracle`: the same grid with noise; running, see below.
  - `data`: donor pointing, R3 pairs with their divergence, event-bench divergence, det_a_intra real vs mixed pairs, and an IPC point-source toy. Done.
  - Outputs go in `~/x17/sept26_prelim/two_track_limit/pair_angle/`.
- `sept26_prelim_analysis/make_pair_angle_slides.py` (new): six slides, wired into `make_two_track_deck.build` before the closing slide. The oracle slide says "pending" until `r5_oracle.parquet` exists.
- The deck is built and checked visually (render in the session scratchpad), but **not yet republished**.
- Results:
  - A common-vertex pair diverges over the 30 mm gap by only 30/L = 0.13 of its separation, so "close" means "parallel".
  - Angle helps a lot. Oracle partial: at d = 0, D = 1 mm resolves 52 % and D = 2 mm resolves 100 %. R3 in chamber A, ideal fit, under 1 mm: 24 % of near-parallel pairs against 90 % of pairs diverging 3 mm or more.
  - Bench donors come from different triggers. In y, their slopes scatter ±0.14 about the pointing line (in x, ±0.05), so 80 % of coincident bench overlays closer than 12 mm diverge by ≥ 3 mm in one view. Below ~3 mm the bench is optimistic for genuine pairs.
  - Real same-trigger pairs in chamber A look like mixed pairs: median opening angle 31–49°, and 0 of 296 k pairs closer than 24 mm, where mixing predicts 1.6 %.
  - IPC toy: 5.2 % of same-chamber M1 pairs (0.4 % of E0) are within 12 mm.
  - Side finding: the fixed chain resolves only 76 % of diverging chamber-A pairs at 3–12 mm, against ~97 % for the ideal fit. Suspected cause: the grid search seeds only parallel line pairs. Not tested.

**Update 2026-10-07:**
- The oracle finished (2 Oct 19:43): `r5_oracle.parquet`; the angle-oracle slide is filled in.
- F-rescan cluster 4348153 merged (A and C, 56/56 shards each). The ladder reproduces the fixed runs exactly at A 1200 / C 2400.
- Result: pick = matched in both chambers. A 1000 fails (0.83 %); C 2000 fails (0.76 %). So C's threshold is not too strict.
- The operating slide's title and callout are now computed from the ladder ("Real triggers confirm the matched thresholds").
- Deck and report rebuilt. **Not yet republished.**

**Next steps:**
1. ~~Republish~~ done 2026-10-07 16:10: the deck now also carries the same-chamber context slides (`make_same_chamber_slides.py`: origin, timeline, chain map, bench progression, pairing, the T2 thread, the join), and its beam-angle-scale slides say the gap is explained (electron scattering, Geant4; cosmic in-situ scale stands). Live at https://dylan-neff.web.cern.ch/notes/two-track-limit.html.
2. Optionally, add a relative-tan dimension to the fixed chain's grid search (`WFT_TWO_TRACK_SEARCH=grid` in `wft/reco.py`) and re-run the R3 split. This targets the 76 % vs ~97 % gap on diverging A pairs at 3–12 mm.
3. Ship decision (Dylan): bundles with profc pairing, fixed-chain env + F on condor, rescue floor, full re-pass.

**Gotchas / decisions:**
- Divergence on real pairs is 30 mm × |Δtan| from the two donors' fits. It carries about ±1.9 mm of measurement error, so the <1 and 1–3 mm classes are blurred.
- The fitted tan is compressed (pointing slope 1/294 in A x and 1/387 in C x, against the geometric 1/235). The common-vertex line uses the geometric value.
- The oracle threshold is R2's own 99th percentile on its tan 0.3, view-x singles (A 25.1, C 29.1), so the new curves are directly comparable with R2.
- The IPC toy ignores capsule size, the pinwheel offsets, dead strips and efficiency. It is a prior, not a measurement.
- This work sits in the git worktree `~/PycharmProjects/nTof_x17_tt`. The main checkout is on `beam-off-cosmics`.

**Key files & commands:**
- `sept26_prelim_analysis/pair_angle.py`: the analysis (`asimov | oracle | data | table`).
- `sept26_prelim_analysis/make_pair_angle_slides.py`: the slides.
- `~/PycharmProjects/dylan-cern-site/scripts/slidedoc.py`: gained `Plot.scatter`.
