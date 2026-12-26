"""mk_findings.py -- FINDINGS.txt; late numbers are read from scsum.csv and the stack tables"""
import pandas as pd,os
R='/media/ucla/work/ntof_pass2/holistic2/redo/'; B='/media/dylan/data/x17/holistic2/redo/'; S=pd.read_csv(R+'scsum.csv').set_index(['set','arm']); f=lambda k,a:'%.3f +- %.3f %%'%(100*S.loc[(k,a),'a'],100*S.loc[(k,a),'a_err']) if (k,a) in S.index else 'NOT RUN'
O='/media/ucla/work/ntof_pass2/ana/scint_stack/ana/';N=B+'ana_r4/scint_stack/ana/'; C=[];E=[]
for a in 'ACD':
    if os.path.exists(N+f'eff_{a}.parquet'):
        x,y=[pd.read_parquet(p+f'confirm_{a}.parquet').set_index('sample').both_on['single_good'] for p in(O,N)]; C.append(f'{a} {x:.3f} -> {y:.3f}')
        x,y=[pd.read_parquet(p+f'eff_{a}.parquet') for p in(O,N)]; m=x.n>2000; E.append(f'{a} {100*(y.eff-x.eff)[m].abs().max():.2f} %')
vc=B+'ana_r4np/same_chamber_late/pass1_C/vertex_excess.csv'; q=pd.read_csv(vc).iloc[0]; VC='%d / %.0f (%+.1f sigma) without them'%(q.k_real,q.k_real-q.excess_pairs,q.excess_sigma); C=', '.join(C); E=', '.join(E); pct=lambda a:100*(S.loc[('r4_no_points',a),'a']/S.loc[('r4',a),'a']-1) if ('r4_no_points',a) in S.index else float('nan')
T=f"""FINDINGS of role redo, 2026-12-26: the downstream analysis and every row of AFFECTED.md on the track tables r4
"present" = outputs of 21 December ($WORK_DATA/ntof_pass2/ana, view stage3_vt). R = {R}  BIG = {B}
M = measured, S = simulated, I = inferred.

(1) ANSWER IN TEN LINES
 1. The position and pose results do not change on r4. All 24 numbers of the capsule pose and all 24 of the track resolution agree with the present ones within 0.05 %.
 2. Three causes explain every change that we looked at: the rebuilt wall and plastic flags of A and the new gate of B (both r4), the complete n_TOF hit export (default since b7cd5814), and an error in det_a_intra.py.
 3. The error: with --tan-max-true, which DOWNSTREAM.sh uses, det_a_intra rebuilds the gate and lets censored tracks through. At all times this adds 26 % (A) and 4 % (C) same-chamber pairs, after 12 ms 3.7 % and 0.2 %. The patch is ready.
 4. The fraction of correlated second tracks after 25 ms is A {f('r4','A')} and C {f('r4','C')}, as before. Without absorbed X-rays and noise corners it is A {f('r4_no_points','A')} and C {f('r4_no_points','C')}.
 5. The complete export raises the tight two-arm pairs from 7,547 to 8,813, and the tracks of A that wall and plastic confirm from 58 to 80 %.
 6. Late tracks have no neutron energy: 77 % of the tracks in the passport of run_145 carried one. It is null from 20 ms on in the patch.
 7. Geant4 12B electrons from the measured pose reproduce the source seen by A and C after 20 ms: x within 0.4 mm, the 2 mm between A and C, and a common height that is 2 mm too low.
 8. Pairs in two chambers: 146 observed, 147.1 +- 4.1 expected from known backgrounds, chi2 67.3 for a toy mean of 69.5 (120 bins), p = 0.55. The background description closes as a whole. We make no signal statement.
 9. Its weakest place is A-C at 110-150 deg: 9 observed, 5.6 +- 0.5 expected, shape p = 0.004 in one of 16 groupings. The same tail is short in the side band away from the capsule axis (19 observed, 10.1 expected), so the tail of the crossing electrons is modelled too short. With the side-band factor we expect about 11.
10. r4 can become the default for A, C and D (from 26 ms) after code.patch. No tested step fails because of r4. Role dwave is building r5, so one switch at r5 would avoid a second round.

(2) TABLE (size, status, consequence, script)
M imaging, A tracks per run x1.23 (1.13-1.29), C x1.001, D x1.005; crossing A -10.97 -> -11.02 +- 0.06 mm | established | old wall flag of A lost tracks | down.sh imaging, cmp.py
M focus split, "A without a wall signal" 215,257 -> 99,389 tracks, median miss 25 -> 81 mm | established | this class is now background; never use the old one | down.sh, cmp.py
M old flag of A lost 13-16 % of A's tracks on their own trigger at all times; in B, C, D it had 0-5 % too many | established | rates.py, rates.csv
M gated tracks per own trigger at 26-40 / 40-74 ms: A 71.4 / 73.2, B 42.5 / 44.6 (charged pulses), C 59.3 / 61.6, D 45.9 / 47.2 % (stat < 0.15) | established | replaces every earlier rate of B | rates.py
M triggers without a hit: 3.5 % (26-40 ms), 4.0 % (40-74 ms) of the recorded ones | established | use pass1_tracks.denominators | rates.py
M chamber_b, run_145: B 7,381 -> 1,969 tracks, predicted wall group hit 52.6 -> 82.6 % (A 84.9, C 81.4, D 75.7) | established | new gate of B selects real tracks | down.sh chamber_b
M gate of det_a_intra: pairs at all times A 42,751 -> 33,841, C 80,716 -> 77,798; after 12 ms A 12,520 -> 12,077, C 9,472 -> 9,454; vertex pairs after 12 ms 286 -> 286, 250 -> 249 | established | apply code.patch | scdiff.py: nearly all lost events hold a censored track
M vertex excess in A, all times, ratio 1.28 +- 0.08 -> 1.18 +- 0.07 | established change, same cause | early window only | same_chamber/pass1_A/vertex_excess.csv
M correlated fraction >= 25 ms: r4 A {f('r4','A')}, C {f('r4','C')}; without points {pct('A'):+.0f} % and {pct('C'):+.0f} % | established | the Geant4 captures columns are void after 20 ms, take csecond's 12B comparison | scsum.py
M vertex pairs in A after 12 ms against mixed pairs: 286 / 327 (-2.4 sigma) with the points, 264 / 258 (+0.3 sigma) without them; C {VC} | likely: the deficit of A came from absorbed X-rays | use X17_DROP_POINTS=1 for pair studies | scsum.py
M tight pairs 7,547 -> 8,813; in sub-runs with a complete old export 6,428 -> 6,427, in the 77 others x2.1 | established | slim export, not r4 | tightattr.py
M det_a_scint, wall and plastic: 44 % (retired tables), 58 % (pass 2, old export, runs 110+114), 80 % (complete) | established | slim export | lane5.sh, log of det_a_scint
M pair_timing: arm alignment unchanged within 0.02 ns; pairs 43,022 -> 19,021; prompt wall in the other arm 2.3 -> 30.0 % | established; the pairs change with pass 2 against the retired chain (I) | down.sh pair_timing
M scint_stack efficiencies change by at most {E}; confirmation of good single tracks {C} | established | no redo for uses at the 1 % level, the confirmation table must be redone. In the samples of all triggers the shift is up to 0.6 % but 10-30 stat. errors (C wall 1.001 -> 0.997): the raw efficiency is equal, only the background correction q changes, because triggers without hits looked like tracks without a tag | stackcmp.py
M passport: neutron energy kept for 3,559 of 15,444 tracks; all other columns identical | established | code.patch | test in BIG/calo_pp
M/S pose check (posecheck.csv): x A -10.89 vs -11.2, C -11.5 vs -11.4; y A -30.5 vs -32.5, C -28.7 vs -30.4 mm | likely (the common 2 mm is inside the pose error) | posecheck.py
S 12B share of capsule tracks 0.95 / 0.92 at 12-16 ms, 0.99 / 0.98 at 16-20 ms (A / C) | likely | posecheck.py
M/S in-focus fraction: data 0.61 (A) 0.57 (C); 12B with 25 mrad 0.70, with 60 mrad 0.58 | established | improve/README finding 11 (data narrower than Geant4 captures) is refuted | posecheck.py
M/S two chambers, by pair (observed / expected): opposite 112 / 107.0 +- 2.9 (p .19), neighbours 34 / 40.1 +- 3.0 (p .78), with B 11 / 13.1 +- 0.8 (p .89) | closes | background model usable | two/model.py, two/model_sum.csv
   composition: crossing electrons 97.5 (S shape with 55 mrad extra smearing fitted on even runs, normalised on the measured side band), two electrons of one 12B 38.0 (S), cosmics 8.0 (M, beam off), unrelated 3.5 (M, displaced time of the same slice)
M/S A-C, 26-76 ms: 61 / 53.7 +- 2.1, chi2 15.3 in 8 bins, p = 0.02; the bin 130-140 deg has 4 / 0.41 +- 0.13 | likely the short tail of the crossing-electron model | below
M/S same tail (100-150 deg) in the side band 30-60 mm from the axis, all slices: 19 observed, 10.1 expected, factor 2.0 +- 0.5 for the crossing electrons; applied to the signal region 10.8 expected, 9 observed (test made after seeing the excess) | likely | the model needs a non-Gaussian tail before the A-C tail is quoted | two/tail.py
TRAP: tof in the slim export is float32 (0.5 ns steps at 7 ms, 8 ns at 75 ms). Use dt_ns.
Looks: 16 groupings of the two-chamber model; one set of cuts (side band and extra smearing of 55 mrad fixed on even runs; odd runs chi2 7.9 in 3 bins there).

(3) FIGURES
fig_two_chambers.png: Opening angle of two tracks from the capsule axis in two chambers, with a wall signal in both arms, for each time slice. The stacked areas are the four backgrounds, the hatched band is their uncertainty.
fig_pose.png: Height and x of the source seen by A and C against the time since the flash. The points are data and the bands are Geant4 with 12B at the measured pose plus captures.

(4) OPEN
- The 110-150 deg tail in A-C: the side band gives its size, but only with 19 events. The angle errors of the existing beam-off A-C lines can give the shape of the tail; we did not do this.
- Two electrons of one capture in two chambers: cannot be predicted with the present samples, because one Geant4 event weighs more than 100 data events. We left this source out. It matters only before 20 ms.
- Neighbouring pairs depend on the normalisation of the 12B simulation (25 %), see csecond and geant.
- The angle of B is known to 2-3 % from pointing only; B adds 11 of the 146 pairs.
- D before 26 ms waits for r5.

(5) PATCHES AND REBUILD
code.patch (5 files, git apply --check passes on c36d5d30): det_a_intra.py (gate repaired; X17_DROP_POINTS=1 drops point_like and corner_fake), same_chamber_compare.py (same switch), track_passport.py, make_passport_report.py, make_passport_deck.py (no neutron energy from 20 ms).
affected.patch: rerun/ntof/pass2/pair_deficit/AFFECTED.md with status and numbers per row (mk_affected.py writes it).
Rebuild: . R/env.sh; bash R/down.sh <steps of DOWNSTREAM.sh>; $PY R/cmp.py. scintillators and chamber_b also need: ~/.venvs/xrd/bin/python R/fetch145.py, then X17_RUNS=BIG/runs. Without points: X17_DROP_POINTS=1 ANA_=BIG/ana_r4np bash R/lane.sh <log> <steps>.
Two chambers: in R/two run sel.py, walls.py, pairs.py, cross.py, simred.py, model.py, fig.py in this order.
Tables: cmp.csv, rates.csv, scsum.csv, gate.csv, gate2.csv, tightattr.csv, stackcmp.csv, bexport.csv, posecheck.csv, two/model.csv, two/model_sum.csv, two/cross_fit.csv. Outputs of all steps: BIG/ana_r4.

DEFAULT VIEW: what changes or breaks with r4
- r4 holds every column of stage3_vt. The switch is one line, pass1_tracks.py:91.
- Same name, new meaning: coinc_*, wall_*, plastic_*, n_coinc_arms (the old ones are coinc_*_old). Readers: focus_split, det_a_intra, scint_stack/extract, track_quality, trackqa_shards, xy_match/build_combos.
- B: tanx and tany are null and gated means a charged cathode. Scripts that need angles of B must read b_tanx, b_tany; scint_x keeps 361,077 of 1,787,839 rows of B.
- trig_this_arm is False, not null, in the beam-off rows.
- quality_refs.json is missing in stage3_r4. quality_join.py needs it if it is run on r4; copy it.
- Fixed paths to the old view: ntof_cosmics/g4_digi/run_pass1.sh and run_pass2.sh, ntof_gamma_flash, rerun/ntof/ringing/window_charge.py, improve/tracking_audit.py, holistic/roles, pair_deficit/team. They keep working and stay on the old tables.
- before_after.py labels would need the new name.

(6) WHAT I DID NOT DO, AND WHAT TO KNOW
- Not run on r4: calibration part of k_arm, insitu_maps, make_overhead_figure, mm_edep_data, run_digi / compare_data, tracking_audit, track_quality, normal_incidence. The pose fits were not refitted, because their input is identical.
- wall_plastic was taken over from escale. Rates with the thermal library were not redone.
- The variant without points was run only for the late windows. sc_cmp stops there because it wants the all-time tables; npfit.py computes the pair fraction with the same function.
- The two-chamber sample was made before three sub-runs of B were rebuilt (0.5 % of B's tracks), and its 12B simulation uses the beam offset (6, 0) mm, not (10.9, 7.0). csecond finds 2-3 % for second tracks from this.
- Two choices in the two-chamber model were made after seeing data: captures were left out, and the simulated neighbours were pooled over eight assignments.
- Unrelated pairs come from the late side of the arrival time (150-600 ns), which is verified only to 450 ns (300 ns in D). We gave them 20 %.
- The memory limit of 4 GB was exceeded by the DOWNSTREAM steps themselves (up to 20.6 GB for one process; at least 30 GB stayed available). For short times three processes ran.
- My board entry of 04:05 on the imaging was wrong and was corrected at 16:37.
- Read-only copy of three slim files of run_145 from EOS (177 MB) in BIG/runs. Nothing outside my two folders was changed except the board.
"""
open(R+'FINDINGS.txt','w').write(T); print('NOT RUN:',T.count('NOT RUN'),'nan' in T)
