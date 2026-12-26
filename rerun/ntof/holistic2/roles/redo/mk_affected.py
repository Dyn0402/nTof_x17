"""mk_affected.py -- AFFECTED_new.md from the measured numbers (values that come from late steps are read from scsum.csv and the stack tables)"""
import pandas as pd,os
R='/media/ucla/work/ntof_pass2/holistic2/redo/'; S=pd.read_csv(R+'scsum.csv').set_index(['set','arm']); f=lambda k,a:'%.3f ± %.3f %%'%(100*S.loc[(k,a),'a'],100*S.loc[(k,a),'a_err']) if (k,a) in S.index else '(not run)'
O='/media/ucla/work/ntof_pass2/ana/scint_stack/ana/';N='/media/dylan/data/x17/holistic2/redo/ana_r4/scint_stack/ana/'; C=[]
for a in 'ACD':
    if os.path.exists(N+f'confirm_{a}.parquet'): x,y=[pd.read_parquet(p+f'confirm_{a}.parquet').set_index('sample').both_on['single_good'] for p in(O,N)]; C.append(f'{a} {x:.3f} → {y:.3f}')
E=[]
for a in 'ACD':
    if os.path.exists(N+f'eff_{a}.parquet'):
        x,y=[pd.read_parquet(p+f'eff_{a}.parquet') for p in(O,N)]
        if len(x)==len(y): m=x.n>2000; E.append(f'{a} {100*(y.eff-x.eff)[m].abs().max():.2f} %')
T=f"""# Which analyses use late tracks as neutron captures?

Since 2026-12-24 we know that most tracks later than ~20 ms after the flash are electrons from ¹²B decay (`report.html`). The list below was made by reading the time cuts in the code. **On 2026-12-26 every row was redone on the track tables r4 (`X17_PASS1_VIEW=stage3_r4`)** by role `redo` of the second wide check; numbers, scripts and figures are in `$WORK_DATA/ntof_pass2/holistic2/redo/FINDINGS.txt`. "Present" means the outputs of 21 December (`stage3_vt`).

Three causes change numbers, and r4 is only one of them:

1. **r4**: the rebuilt wall and plastic flags of chamber A, and the new gate of chamber B. Nothing else moves in A, C and D.
2. **The complete n_TOF hit export**, the default since `b7cd5814`. The old export missed an n_TOF run in 77 of 293 sub-runs.
3. **An error in `det_a_intra.py`**: with `--tan-max-true` (used by `DOWNSTREAM.sh`) the gate was rebuilt without the censored-window cut and without `hv_ok`.

| Analysis | Status | Result |
|---|---|---|
| `ntof_calorimetry/wall_plastic.py`, electrons ≥ 40 ms | **done** (role `escale`) | compared with ¹²B electrons at the measured capsule pose: plastic data/Geant4 0.969, 0.989 (A), 1.031, 0.994 (C); wall 0.89, 0.85 (A), 0.97, 1.01 (C). The mirrored bars of C are fixed. Old outputs in `<calo>/wp` are void |
| `ntof_calorimetry/track_passport.py` | **done** | 77 % of the 15,444 tracks of run_145 (11,885, later than 20 ms) carried a neutron energy without meaning. It is now null from 20 ms on; no other number of the passport changes. Its Geant4 comparison still uses capture electrons and is valid only for 12–20 ms (23 % of the tracks) |
| `capsule_pose.py`, `capsule_tof.py`, data side | **no redo needed** | r4 equals the present view: largest shift of a crossing 0.05 σ. The pose fits read only these curves |
| `capsule_pose.py`, interpretation | **replaced** | late tracks are fitted with the ¹²B source (`capsule_b12_fit.py`). Check with Geant4 at the measured pose: x agrees within 0.4 mm; the 2 mm between the heights of A and C, and their drop by 1–2 mm at 12–16 ms (5–8 % captures among the capsule tracks), are reproduced; the common height is 2 mm lower in the simulation. The pose fits with an Al-capture template (`pose2*`) must not be quoted |
| `det_a_intra.py`, `same_chamber_*.py`, pair fraction ≥ 25 ms | **done** | correlated pairs per event, A / C: present {f('present','A')} / {f('present','C')}; r4 with the gate repaired {f('r4','A')} / {f('r4','C')}; also without absorbed X-rays and noise corners (`X17_DROP_POINTS=1`) {f('r4_no_points','A')} / {f('r4_no_points','C')}. The Geant4 columns of `same_chamber_compare` (captures) are void after 20 ms; compare with ¹²B (role `csecond`: data/simulation 1.23 ± 0.09 in A, 1.35 ± 0.09 in C) |
| `ntof_scint_stack/`, efficiencies | **no redo needed** | largest change of an efficiency: {', '.join(E)} (r4 and complete export together). In the samples of all triggers this is more than the statistical error; the raw efficiency is equal and only the background correction moves, because triggers without hits had looked like tracks without a tag (wall of C 1.001 → 0.997). B: identical hits in the triggers that both exports contain |
| `ntof_scint_stack/`, confirmation table | **redo when quoted** | share of good single tracks with wall and plastic: {', '.join(C)}. The old value was too low because of missing hits |
| `rerun/ntof/improve/`, `rerun/ntof/ringing/` | **no redo needed** | the source position is measured from the same tracks, and cosmic lines fix the scale; only the name of the source changes. One statement is void: the comparison of the capsule image width with Geant4 capture electrons (`improve/README.md`, finding 11). Against ¹²B electrons (in-focus share 0.70 with 25 mrad, 0.58 with 60 mrad) the data (A 0.61, C 0.57) are wider than the simulation, not narrower |
| rates that use the thermal library with its Al gammas | **open, not usable after 20 ms** | Geant4 emits the 7.72 MeV gamma in 66 % of the captures, evaluated 21–27 %. Before 20 ms the captures need the corrected cascade; not redone here |

**Added 2026-12-26 (first wide check, `rerun/ntof/holistic/`):**

| Analysis | Status | Result |
|---|---|---|
| `pair_timing.py` | **done** | wall timing between the arms unchanged (means within 0.02 ns, widths within 0.02 ns, 23.0 instead of 19.7 million triggers). The pairs changed with the tracks of pass 2: 43,022 → 19,021, prompt wall signal in the other arm 2.3 → 30.0 % |
| `det_a_scint.py` | **done** | tracks of A with wall and plastic: 44 % (retired tables) → 58 % (pass 2, old export, runs 110 and 114) → 80 % (complete export). Pointing tracks 85 % |
| `tight_coincidence.py` | **done** | 7,547 → 8,813 tagged pairs (+16.8 %), entirely from the complete export: ×2.1 in the 77 sub-runs, 6,427 of 6,428 pairs identical elsewhere |
| `slim_export.py` | **trap** | `tof` is stored as float32 (steps of 0.5 ns at 7 ms and 8 ns at 75 ms). Take time differences from `dt_ns`. `scintillators.py` and `chamber_b.py` use `tof` and need the ROOT slims of run_145, which are now on EOS only |
| one common trigger edge, B plastic at 50 mV/MeV | **done** (role `escale`) | edges and curves per bar in `ntof_calorimetry/scint_cal.py` |
| selections with `coinc_A` | **done in r4** | the old flag lost 13–16 % of A's tracks on their own trigger, at all times. Capsule imaging gets 23 % more A tracks; its crossing moves by −0.05 ± 0.06 mm. "A without a wall signal" shrinks from 215,257 to 99,389 tracks and is now background (median miss 81 instead of 25 mm) |
| chamber B | **done in r4** | run_145: 7,381 → 1,969 gated tracks, which hit the predicted wall group in 82.6 instead of 52.6 % (A 84.9, C 81.4, D 75.7 %). `tanx`, `tany` stay null |
| D tracks before 26 ms | **open** | flag `d_early`; role `dwave` prepares new D tables |
| late rates and tracks per trigger | **done** | use `pass1_tracks.denominators`. Triggers without a hit are 3.5 % (26–40 ms) and 4.0 % (40–74 ms). Gated tracks per own trigger there: A 71.4, 73.2, B 42.5, 44.6 (charged pulses only), C 59.3, 61.6, D 45.9, 47.2 %, errors < 0.15 |
| pair counts in one chamber | **done** | see `det_a_intra.py` above |
| pairs in two chambers | **done** | new selection: arrival time `t_arr_ns` and a wall signal in both arms. 146 pairs from the capsule axis in 8–76 ms, all six combinations, against 147.1 ± 4.1 expected (crossing electrons 97.5, two electrons of one ¹²B decay 38.0, cosmics 8.0, unrelated tracks 3.5); χ² 67.3 where toys give 69.5, p = 0.55 (120 bins). Weakest part: A–C at 110–150°, 9 observed and 5.6 ± 0.5 expected, shape p = 0.004, one of 16 groupings looked at; the same tail is short by a factor 2.0 ± 0.5 in the side band away from the axis, so the crossing-electron model has too short a tail. No signal statement |
| early background from the Geant4 capture library | **open** | 3 to 10 times too low at 1–20 ms; cannot be decided with the present samples |
"""
open(R+'AFFECTED_new.md','w').write(T); print(T.count('(not run)'),'not run'); print(', '.join(C),'|',', '.join(E))
