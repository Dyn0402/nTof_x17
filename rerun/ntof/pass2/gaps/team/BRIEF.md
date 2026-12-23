# Team brief: why does chamber D's drift gap read 3.6 mm short at n_TOF?

Repo: /home/dylan/PycharmProjects/nTof_x17 (read its CLAUDE.md rules: no new data, no hardware checks, ever). Python: .venv/bin/python.

## Observation
Start with rerun/ntof/pass2/gaps/report.html and the code beside it (gap_lines, gap_bench, gap_bench_halves, gap_position, gap_closure, gap_methods).
Gap = v_ang x T_box / ratio. v_ang: strip speed over true track slope (n_TOF: cosmic lines through opposite chambers A-C, B-D; bench: M3 telescope).
T_box: box fit of the median summed charge column. ratio: from simulated muons with a known gap on real noise.
Same recipe, bench -> n_TOF (mm): A 28.7 -> 28.0, C 28.6 -> 28.6, D 29.6 -> 26.1. B has no n_TOF value.
D halves: bench long run 30.0 / 30.0; n_TOF x<0 27.5 (X view) / 26.6 (Y), x>0 24.6 / 24.6. Column duration of D along x from about 950 ns (x=-160..-80)
to 800 ns (x=+80) and 650 ns (X view only, x=+160, few events). A and C also have a ~1 mm slope along x.
These are observations by one session, not established facts. Check anything you lean on. The cause is unknown; "the method is wrong" is a possible answer.

## Known weak points
- D lines: only 664 (X) / 783 (Y), and they use chamber B's positions. kw of D is 0.854/0.872 against ~1 in A, C.
- rerun/ntof/tests/d_b/FINDINGS.md: D's timing and angle velocities differed by 12 %. Pointing D's beam tracks at the capsule needs tan x 1.12.
- D is noisy (only 40-58 % of simulated events pass the single-cluster cut); its column end is gradual, unlike A and C.
- The bench D run had badly seated X card 1 (use x_p0 > 200 for X; rerun/det7_pogo). Bench and n_TOF differ in gas (water), amplification voltage and pressure.
- Both at drift 700 V in D according to the run registry (rerun/ntof/ntof_registry.csv): not verified against monitored voltages.
- The record is 20 x 60 ns = 1.2 us at n_TOF, 32 samples on the bench.
- Water rises/falls with time: v changes by period. Noise doubled on 23 July. D chamber is det7, A det3, C det6, B det2.

## Data
Column npz per file: /media/ucla/work/ntof_pass1/vt_npz/run_*/<subrun>/vt_*_{A,C,D}.npz (all of them, 0.9 GB); v(t) table /media/ucla/work/ntof_pass1/vt/vt_smooth.parquet
(trigger beam / cosmic). Line profiles and simulations: /media/ucla/work/ntof_pass2/gaps/. Tracks: $WORK_DATA/ntof_pass2/ via sept26_prelim_analysis/pass1_tracks.py.
Bench: /media/ucla/work/ntof_pass2/gaps/bench, /media/dylan/data/x17/cosmic_bench (det6_det7 = C and D). Bench gaps: rerun/paper1_gap/.
Detector facts: docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md. Parameters: docs/PARAMETERS.md. EOS from the desktop without 2FA:
~/.venvs/xrd/bin/python with XRootD on root://eospublic.cern.ch (/eos/experiment/ntof/data/x17/...). lxplus: `ssh -o BatchMode=yes lxplus` only.

## Working rules
- Write only in your own folder /media/ucla/work/ntof_pass2/gaps/team/<your name>/. Do not edit the repo, commit, delete, or change shared inputs. Import the repo code; copy a script to change it.
- At most 3 processes and 6 GB of memory each (five of you share the machine). No condor jobs. Do not touch cluster 4887233.
- Write scripts that finish in about a minute where possible; split long ones.
- No sending mail or publishing anything.
- State the prediction of a hypothesis BEFORE looking at the test. Give errors, and say when a test cannot discriminate.

## Working together
Board: /media/ucla/work/ntof_pass2/gaps/team/BOARD.md. Append only, with `cat >> BOARD.md`, each entry headed `## <name> <HH:MM>`. Post (1) your hypothesis predictions early, (2) each result as it
comes, with numbers and the script path, (3) challenges to others' entries and answers to challenges addressed to you. Read the board before each new test and again before finishing.
If your data can test someone else's hypothesis, do it and post it. Finish with FINDINGS.md in your folder: what is established, what is refuted, what cannot be decided, confidence, and what evidence would change your mind.
