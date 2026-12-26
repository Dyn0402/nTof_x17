# X-rays next to cosmic muons on the bench (for Paper I): shared brief, 2026-12-26

Question (Dylan): n_TOF showed point-like deposits next to tracks with Ar K (3.0 keV), steel K and Cu K lines
(`rerun/ntof/holistic/roles/close/FINDINGS.txt`). Can we do the same on the cosmic bench for Paper I?

Shared inputs, all under `$WORK_DATA/nTof_x17/bench_xray/` (= /media/ucla/work/...):
- `june_tests/<run>/<subrun>/decoded_root` full waveforms, 512 strips x 32 samples x 60 ns per view, NO zero suppression. `fetch.py` fills it
  (order A1, A2, B(+A3), C/D, E); a file is complete only when its size equals EOS (`fetch.py -n`). Same place: `Analysis_pass1/...` tables.
- `clusters_<row>.parquet` from `find_blobs.py <row>`: every connected region per view (columns in its docstring). Rows A1 = Run 1, A2 = Run 2,
  B, A3 (chamber A, 6-22 night), C, D, E.
First look, Run 1, about 32.5k events (rough cuts: < 90 strips over 6 sigma, rt_x < 2.6 samples, onset in x and y within 2 samples, charge asymmetry
within 0.25 of the tracks): 373 compact deposits, 282 with a track elsewhere; Q/(median track Q) shows a peak at ~0.45 and an excess near 1.1;
30-36 % have saturated samples. Good displays: file 000 events 37 and 169.

Rules
- Chamber names A = mx17_3, B = mx17_2, C = mx17_6, D = mx17_7, E = mx17_4. Gas Ar/iC4H10 95/5, sampling 60 ns.
- No hit times for positions or depths. Deposits come from the waveforms. Saturation: 12-bit ADC, use `rail_arrays`, censor, never read as charge.
- Every cut chosen on Run 1; Run 2 is the confirmation sample: apply the frozen cuts once and say so. Say what is post hoc.
- A null for each claim. State numbers as value +- error, with the script. A result that does not support X-rays is as welcome as one that does.
- 16 cores are shared by several roles: at most 5 processes each. Scripts should finish in about a minute; split longer work.
- Scripts and FINDINGS.txt in `rerun/bench_xray/<role>/`, data and figures in `$WORK_DATA/nTof_x17/bench_xray/<role>/`. No commits, no edits
  outside your folder, no paper edits. No proposals for new measurements: the detectors are gone.
