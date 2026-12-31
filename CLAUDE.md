# nTof_x17 — working notes for Claude

## THE DATASET IS FINAL — we no longer have access to the detectors

**No more data can be taken: not on the cosmic bench, not at SPS, not at n_TOF.** The chambers are
gone (Dylan, 2026-10-16, after asking several times). Every open question must be answered with the
data we already have, plus simulation (Magboltz, Garfield, Geant4) and the literature. **Never suggest
a new run, a dry-gas run, a new scan, a re-measurement or a hardware check**, not in chat, not in a
handoff, not in a report's "next steps". If a question cannot be answered from existing data, say
so and write it down as a stated limitation.

## Reconstruction basis — read this before writing any analysis

**Never reconstruct position, angle or drift depth from `combined_hits` times.**

A per-strip hit time is an *aggregate* of charge from several drift depths: drift
diffusion and the prompt footprint mix neighbouring depths onto each strip (any
µTPC, metallic too), and on the Y view the RC spreading along the resistive strips
adds to it (X has none). It compresses the drift-time ladder by 20–30 % (det3 vs
M3: X 1.19, Y 1.37), reads ~2–4° too steep, and makes the reconstructed cluster
fan away from the true track with depth. The pass model reproduces it; a metallic
readout would keep most of it (P0, 2026-11-05:
`papers/paper2/hits_daq/P0_XBIAS_2026-11-05.md`). Never describe it as "29 %
delayed copies at 47 ns": that was the retired copy kernel's effective fit. This is estimator-independent — rising edge, CFD and matched filter
all show it — so no threshold change fixes it. Measured, with displays, in
`RECONSTRUCTION_BASIS.md`; decided 2026-07-28.

Hits are still the right input for **candidate finding** (which events/strips to
look at) and **QA** (rates, amplitudes, occupancy, detection efficiency).
Geometry comes from the waveforms (`decoded_root`) through the forward-model
reconstruction in `wft/`.

If an analysis you are about to write needs a position, an angle or a depth,
check the migration status table in `RECONSTRUCTION_BASIS.md` first.

## Coordinates: +y is up (stage-3 y was mirrored 2026-09-07 → 10-13; fixed and regenerated 10-14)

**+y is the beam direction, up.** The y view keeps its position and flips its tan (`COORDINATES.md`). Every live
stage-3 set was regenerated on 2026-10-14 and carries `y_convention: "up"` in its sidecar; **the superseded
`stage3_is2_v1_pilot` was not and is still mirrored**, as is any table without the flag. Read stage 3 through
`build_tracks.y_up(df, path)`, which handles both. What moved: `Y_FLIP_AUDIT.md`. The capsule source (band
crossing) is at −31 (A) / −35 (C) mm, the nose, where Geant4's capsule puts it (−28 by the same estimator).

**Never decide an axis sign from a self-consistency test.** corr(position, tan), A–C lines and band slopes are all
blind to a global mirror. Pin every orientation to an external fact, such as cosmic muons going down or a PMT
position, and write that fact next to the constant. Frame, conventions and the evidence: `COORDINATES.md`.

## Layout

- `cosmic_bench_analysis/` — the original (hits-based) June cosmic analysis
  library. Still runs; being superseded topic by topic. `M3RefTracking.py` and
  the alignment/plot helpers are reference- and position-side and remain valid.
- `mx_june_cosmic_qa/` — June cosmic-bench QA scripts (01–47) and the run
  registry `qa_config.py`. Entry point: `MICROTPC_RUNBOOK.md`.
- `mx_june_cosmic_qa/waveform_first_threading/` — the waveform-first study that
  established the basis above; `WAVEFORM_FIRST_THREADING.md` is the report.
- `mx_july_beam_qa/`, `ntof_*` — July beam and n_TOF work. **Our n_TOF data
  taking ended the morning of 2026-08-10** — the dataset is final (last run with
  beam 224715). n_TOF keeps running *other* experiments, so new runs on the DAQ
  page and under `/eos/experiment/ntof/` are not ours: identify ours by **run
  title**, never by recency or run-number proximity.
- `ntof_cosmics/` — the 47 beam-off cosmic runs (inventory) and the
  through-going-particle background; `clock_match.py` puts beam-off DREAM
  triggers on the n_TOF clock (~10 ns) with no flash. Entry point: its README.
- **Same-chamber pair reconstruction**: two-track separation (T1) and single-track
  angle truth / the seeder (T2), both on main since 2026-10-12. Map of both, how they
  constrain each other, and the latest results on the is2_v2 re-pass:
  `sept26_prelim_analysis/SAME_CHAMBER_PAIRS.md`.
- `papers/` — the two MX17 companion papers (LaTeX), synced to Overleaf by `papers/overleaf.sh`;
  figures come from `papers/<paper>/figures.toml` via `papers/make_figures.py`. Its README is the workflow.
- `ear2_room/` — 3D model of the EAR2 hall, beam line, floor shielding and our set-up by date, for the background material
  (starting point of the Geant4 room). Corrections go in `edits.json`; photos and n_TOF slides stay out of this public repo. Its README first.
- `ntof_scint_stack/` — every SiPM wall, plastic and liquid mapped (efficiency,
  response) by the MM tracks that point at them; output in
  `/media/dylan/data/x17/scint_stack/`. Its README has the track-extrapolation
  calibration (note: on the retired chains stage-3 `tanx = k · tan_raw`, not `/ k`; on n_TOF pass 1 k = 1 and tan_raw is the v(t) tan).
- `ntof_pedestal_qa/` — the DREAM pedestal history of the n_TOF campaign, per
  channel and per chip. Two of its findings are campaign-wide and are listed
  under "Two n_TOF conditions" below; read them before comparing anything
  across 23 July or using chamber A in run_79.
- `common/` — strip maps, active area, shared config.
- `docs/PARAMETERS.md` — every reconstruction and analysis parameter (fit outputs, footprint model, v/w0/kw and the
  bow, registry columns, alignment, efficiency/s68 definitions, gates, SPS specifics): what it means and where it is set.
  Update it in the same commit when a parameter changes.
- Bench data: `/media/dylan/data/x17/cosmic_bench` (mirror at
  `~/x17/cosmic_bench`); waveforms in `<run>/<subrun>/decoded_root`.
- Desktop data, 2026-12-22: `cosmic_bench` stays local for Papers I and II, and all of it is on EOS (the files that were
  only on the desktop: `cosmic_bench/desktop_only_2026-12-22/`, with README and checksums). **Deleted locally, on EOS:**
  `sps_run53_det4_check/staging` (EOS `p2_sps_july/sps_run53_det4_check/staging`; `mx_june_wft`, `rerun/model_audit` and
  `rerun/pogo_check` read it) and `beam_july/runs/run_{79,145,149}` (EOS `july_beam/runs`). Fetch a run back before using
  them; commands in the `*.MOVED.txt` files beside the old paths.
- venv is `.venv` (`../../.venv/bin/python` from a subdirectory).
- **On condor, run the lock venv through `/afs/cern.ch/user/d/dneff/bin/lockpy`**, never
  `/eos/user/d/dneff/venvs/ntof-lock-cvmfs/bin/python` or its `activate`: importing the venv off EOS FUSE is what the
  "usual EOS read errors" were (Errno 5 / status 126; ~half of n_TOF job starts on 11-05). `lockpy` stages a checksummed
  tarball into the scratch dir. Finding, checks and the guards (a PreToolUse hook and an lxplus `condor_submit` shim
  that refuse EOS-FUSE software): `rerun/condor/README.md`. After rebuilding the venv, run
  `rerun/condor/pack_lock_venv.sh`. A job failure rate is a bug to explain, not "the usual". Pass outputs differ
  in the last digits between worker nodes: compare with a tolerance, never by bytes.

## Two n_TOF conditions that will silently bias an analysis

Both were measured from the pedestal runs and confirmed against the data;
`ntof_pedestal_qa/README.md` has the evidence and the caveats.

**The noise floor doubled on 23 July and never came back.** The DREAM readout
clock divider went 6 → 4 (`RdClk_Div`, sampling clock unchanged) and the
per-channel residual noise rose **×2.0 on all eight FEUs at once** — so did the
5σ threshold the DAQ loaded. This splits the campaign in two, and **the entire
production period is on the noisy side**. The bracketing pedestals are 23 July
10:05 (old) and 16:47 (new), so:

| | |
|---|---|
| **run_67 and earlier** | old, quiet configuration (run_67 ends 09:52) |
| **run_68** | 14:54–16:08, *inside* the bracket — not placed by the pedestals. It loaded the 10:04 pedestal, which suggests the old configuration, but that is an inference, not a measurement. Exclude it or check it directly. |
| **run_69 onward** | new, noisy configuration (run_69 starts 17:27) |

Never pool amplitude, threshold, efficiency or hit-rate numbers across that
boundary without saying so. The coherent common mode did *not* change, so a
single overall gain factor does not undo it.

**Chamber A x-view connector 8 was dead through run_79.** Channels 448–511 of
FEU 3 were electrically disconnected from 22 July to the 27 July access — every
sub-run of run_79, the first long production run. 41 of those 64 channels
recorded no hits at all. Any A-x occupancy, efficiency or cluster study on
run_79 must mask them; the strips are live again from run_83.

## Paper Overleaf: shared with Stephan, edit safely

Stephan edits Paper I in Overleaf, possibly while a session edits the repo. Before touching `papers/*/` text or pushing:
`papers/overleaf.sh status paper1`, then `pull`. Never remove a hold (`papers/.overleaf-hold-*`) or resolve a pull
conflict without Dylan's say-so: stop and report. A push is refused while Overleaf has edits the repo has not merged.
Don't edit a section Overleaf changed since your last pull, don't regenerate a figure Stephan replaced, push small and
often, and list the pushed files in the report.
Full rules and the command table: `papers/README.md` § "Shared editing with Stephan".

## Paper I is BLOCKED from publication (Dylan, 2026-12-20)

Do not submit, post or publish Paper I (`paper1_v5`) or the technical report, on arXiv, to JINST or on a public page, until
the bulk-mask question is resolved. Writing, building and Overleaf pushes go on as usual. The reason, what resolves it and
how to lift it: `papers/PUBLICATION_BLOCK.md`. Only Dylan lifts it; don't remove the banner in the two `main.tex`.

## Paper prose: Dylan's style

Before writing or editing paper text, read `papers/WRITING_STYLE.md`: simple and pedagogical, one claim per sentence, no
aphorisms or shorthand, each figure introduced by name. `papers/check_rewrite.py` checks a rewrite kept its numbers.

## Reporting results — write an HTML report, not just PNGs

Every analysis should ship a `report.html` in its output directory alongside
the figures. The DAQ web page serves them: its **Analysis tab lists any
`.html`** in an analysis directory and opens it inline, so results are readable
from the control-room browser with no file-system access.

- **Generate it, don't hand-write it** — a `make_report.py` in the analysis
  package that builds the HTML from the tables, so re-running after the
  analysis updates numbers, charts and verdict text together. Reference model:
  `ntof_july_analysis/leadshield_compare/make_report.py`.
- Reference figures with **relative links** (`figures/x.png`) — the DAQ's
  `/analysis_file/<relpath>` route is path-based, so the same file works from
  disk, from the web page, or copied elsewhere.
- Lead with the answer: verdict → headline numbers → what was compared → the
  tables → figures with captions → **what the result does not rule out**.

## Conventions

- **X17 lifetime (since 2026-12-09):** new X17 signal simulations include the decay length, τ = 4.9 ± 1.2 ps
  (arXiv:2612.11335) as the baseline, with the prompt case next to it. In the ³He capsule about 6 % of the X17 decay
  outside the gas at 4.9 ps (toy), so the paper's acceptance needs one check, not a redo. Plan:
  `~/PycharmProjects/lnl_x17/lifetime/X17_LIFETIME_PLAN.md` §8.
- The M3 reference recipe lives in `qa_config.py` (χ² < 1.0 and NClus = 4) —
  pass `M3_MIN_NCLUS` explicitly to every `M3RefTracking(...)` call; the class
  default is shared with other packages.
- Detector-local frame: x/y from the strip maps, z = drift depth from the mesh.
- **The expected IPC spectrum comes from `sept26_prelim_analysis/ipc_born.py`,
  not from `pair_physics.py` and not from `IPC/capture = 2.1e-3`.** That
  2.1e-3 (the rate tables, the INTC proposal, `mpgd26/make_x17_rate.py`) is
  Viviani et al.'s ratio at E_n = 0.17–2 MeV, where a p-wave 1⁻ resonance
  dominates. Below ~2 eV — which is every neutron after the 1 ms flash veto —
  that resonance is gone and only two s-wave channels are open: 1⁺(³S₁)→0⁺ M1,
  which is the measured 55 μb (n,γ), and 0⁺(¹S₀)→0⁺ E0, which **emits no real
  photon at all** and so is not bounded by the (n,γ) cross section. The E0
  continuum is far broader in opening angle (11 % above 109° against M1's
  4.6 %), so the mix changes the X17-region background, not just its
  normalisation. Full argument and validation:
  <https://dylan-neff.web.cern.ch/x17/ipc-continuum/>.
- **Take positions from pointing, not from the shape of a distribution.** A fit
  to the shape of a track-position distribution (an acceptance ray trace, a
  profile fit) is dominated by each chamber's own efficiency along that axis,
  dead strips and noisy columns; a pointing estimator (the band crossing: the
  correlation of angle with position) is not. Measured 2026-09-14 on the
  capsule height: per 100 % efficiency tilt, 0.3–3.7 mm for the band crossing
  against 32–65 mm for the ray trace. So chamber-to-chamber differences in a
  shape fit are not alignment, and when two such estimators are combined only
  the part common to all chambers means anything. Evidence and the mistake it
  came from: `capsule_y.py --sensitivity` and the Outcome box of
  `sept26_prelim_analysis/HANDOFF_CAPSULE_Y.md`.
- **The detector description changed on 2026-12-14** (board 0.53 mm not 1.70 mm; insulator under the resistive strips
  53 µm effective not 70.5; mesh Asada MS-400/19, 19 µm wire, calendered to 23 µm, 0.0071 g/cm²). **On 2026-12-16 the
  resistive strips were locked at 486 µm wide on a 780 µm pitch** (the pad pitch; gaps over the pad centres, measured; was 550 on
  800 µm, or 100 on 488): there is no 31.2 mm strip/pad beat. **Pillars (2026-12-20): `3498A_bulk.gbr` is the WRONG mask** (Dylan). The
  tracks show a triangular grid, 4.49–4.50 mm spacing, effective Ø 1.0–1.5 mm, 4–10 % of the area; never quote Ø 0.6 mm on a
  square 4.68 mm grid for A–E. The real mask's dot size is open (Stephan). Geant4 still has the wrong grid; ledger §0c. **The reference for every detector number is `docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md`**
  (primary sources only; plan tables and handoffs are not ground truth). An OPEN item there stays open: never write a
  decision Dylan has not made (e.g. the sheet resistance). **Decided 2026-12-17 afternoon, never ask again** (ledger §0):
  nothing fills the CAD's 1.70 mm slot (only the 5 mm Rohacell, glued directly under the board); the pad vias are NOT
  filled (open plated barrels; only the plating thickness is assumed); the 5 mm window–cathode gap is flushed by the
  chamber gas; the chamber distance is 239.6 / 239.1 mm for the simulation (the n_TOF analysis frame, 234.6, moves only
  when the n_TOF work resumes). **Paper I first: no n_TOF Geant4 library and no n_TOF physics comparison until it is finished; the track tables (stage 3 of pass 2) were released on 2026-12-20.** The reconstruction reads
  none of it. Every Geant4 sample, response kernel and field map made before that date carries an older chamber. Before
  quoting a simulated number, or working in a folder that uses one, read `docs/detector_spec/CHANGES_2026-12-14.md`: it
  says which simulation has which chamber, what is redone and what is still to do, folder by folder.
- **The rear 2 mm aluminium sheet of the SiPM walls was on in May and OFF on all four walls in July–August 2026** (Riccardo Mucciola, 2026-12-28; only black
  foils stay). The front frame stays in the model. Geant4 samples made with `--mechanics` before 2026-12-28 (library `g3163d6b`, the ¹²B samples) contain the sheet and
  are wrong for July. Facts, other aluminium not to confuse it with, and effects: `docs/SIPM_WALL_ALUMINIUM.md`.
- **SPS gas:** the CO₂ epoch (runs 53–58 and run 59's beam data) is the ATLAS NSW mixture Ar/CO₂/iC₄H₁₀ **93/5/2**, never 95/3/2; the CF₄
  epoch is 88/10/2; `run_config.json`'s `Ar/Iso 95/5` is stale. Evidence and what still carries 95/3/2:
  `docs/GAS_MIXTURES.md`.
- **All n_TOF results in one place: `rerun/ntof/results_page/` (public note `ntof-results`; update the section there when a number changes). State of the comparison with Geant4: `rerun/ntof/holistic10/README.md` (latest: hall model with the corrected beam, and traps: Geant4 11.2.1 captures, ³⁶Ar, photon weights), `rerun/ntof/holistic9/README.md` (the DAQ pulse lists miss 22 % of the protons, and some table clocks are local time), `holistic8/README.md` (November to May data), `holistic7/README.md` (absolute capsule numbers), then `holistic6/`, `holistic5/` and `holistic4/README.md`** (2026-12-30). The plastic energy scale was corrected
  (`ntof_calorimetry/scint_cal.py`: always pass `run=` or `period=`). Stated limit, cause unknown: early 3–7 MeV pulses are 1.9–2.6 times Geant4, and it is not aluminium (²⁸Al activity). The A–C pairs
  agree since crossing electrons are no longer aimed at the capsule. No X17 limit from these data. **The EAR2 beam profile file is in the FLUKA axes (hall turned by 141.84°; public maps give 140 ± 3°; `ear2_beam.beam.to_chamber`)
  and the capsule is at 19.65 m, not 19.3 m**: absolute capsule numbers made before 2026-12-30 have neither correction; never apply only one.
- **Absolute n_TOF predictions use `ear2_beam/flux.py`** (Dylan, 2026-12-27): the 2021 flux file × 0.96 (thermal) or × 0.98 (above 0.1 eV). Not for predictions
  normalised to our own captures, and never twice.
- Anything calibrated (kernel, template, v, gap map) is per detector **and** per
  run condition. A bundle used outside its conditions is a silent error.
- **Dead channels: one treatment everywhere** (closed 2026-10-26). A bundle's `dead` list (census dead + shorts,
  `rerun/channel_layer/`) is censored in the fit (unknown charge, not zero), and the seeder bridges dead strips and pads
  windows by live strips (`WFT_DEAD_SEED`, default on, bench and beam). All five bench chambers carry their mask. Don't
  re-gate a mask on χ²/dof: censoring lowers the dof more than the χ². Evidence: `rerun/channel_layer/README.md`.
- **The sharing kernel must have c2 < c1**, always: the ±2 strip is reached only
  through the ±1. Every bundle shipped before 2026-08-21 had it backwards (det3
  1.14, det2 1.53, det7 1.75, det4 2.12) because the ref-pinned cosmic χ² is
  flat in that direction. `wft.calib.check_kernel_ordering` now refuses such a
  bundle at load, save and install, and every product built on one was retired
  and re-reconstructed — record `mx_june_wft/RETIRE_C2GTC1_2026-08-21.md`. The
  copy-amplitude kernels (r06 and before) are themselves superseded: the pass
  uses the physical RC kernel (`build_matrix_rc`, no fitted copy amplitudes;
  `rerun/RERUN_PLAN.md` §0, the `fe` recipe in `rerun/REPROCESSING_TODO.md`).
  On an old r06 bundle the stored `c2` is literally `0.0` and the ratio lives in
  `c2_over_c1`: read it with `wft.calib.effective_c2`, never `hyper['c2']`.
- **History of the analysis and what each lesson requires of the chain**:
  `rerun/history/LESSONS.md` (generated from `rerun/history/timeline_data.py`).
  Check it before re-deciding anything. The pass plan is `rerun/PASS_PLAN_2026-10-28.md`.
- **The from-scratch pass is done (2026-10-30).** All bench and SPS products are in EOS `Analysis_pass1` (code `6a0bb1f`),
  calibrated from nothing; all five chambers pass G1 against the audit. Analysis reads those tables, not Analysis_rr1 or the
  audit bundles. Status, findings and exclusions: `rerun/PASS1_STATUS_2026-10-30.md`; per-row ledger `rerun/PASS1_LEDGER.md`.
- **n_TOF pass 1 is done too (stage 3 final 2026-11-20)**: EOS `july_beam/Analysis_pass1/stage3/`, ledger clean. Every n_TOF
  analysis reads it through the analysis view (`$WORK_DATA/ntof_pass1/stage3_vt/`, v(t) angles under the plain column names,
  `gated` = true |tan| < 0.5, no k; `sept26_prelim_analysis/pass1_tracks.py`, `paths.STAGE3` / `paths.RECO`). The earlier sets
  (`stage3_fullpass`, `stage3_is2_v2[_cf]`, `kcal_*`, the is2 bundles) are retired: `rerun/ntof/RETIRE_PRE_PASS1_2026-11-20.md`.
  Migration status and every number against the retired chain: `rerun/ntof/PASS1_DOWNSTREAM.md`.
- **n_TOF pass 2 replaces it (2026-12-21, Dylan).** Chambers at **239.6 / 239.1 mm** (`geometry.W_STRIP` = 35.1 by default; pass 1
  needs `X17_W_STRIP=30.1`, and `pass1_tracks` refuses tables built at another distance). Stage 3 on EOS `Analysis_pass2/stage3/`
  (+ `stage3_calib/`: κ, angle maps, lines); `pass1_tracks` reads `$WORK_DATA/ntof_pass2/` (`X17_PASS=ntof_pass1` for the old pass;
  the module and the chain label `pass1` keep their names). Analysis view = stage 3 + v(t) + r3 spline map + censored window + flags
  r28 and B box. **Default view since 2026-12-27: `stage3_r5`** (`rerun/ntof/pass2/r5/README.md`): voltage
  cuts, rebuilt coincidence flags, D repaired at 18–30 ms; early rates need `r5/cal/early_efficiency.csv`; `X17_PASS1_VIEW=stage3_vt` for the old one. Downstream: `rerun/ntof/pass2/DOWNSTREAM.sh`; before/after `rerun/ntof/pass2/before_after.html`; the tracks cannot
  measure the distance, and the n_TOF drift gaps are A 27.7, C 29.1 and D 26.7 mm (n_TOF − bench −1.1, +0.2, −2.9; D's cathode foil most likely closer to the mesh, inferred): `rerun/ntof/pass2/gaps/report.html`.
