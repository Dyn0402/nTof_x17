# Board

## trigger 09:18
First facts from the repo. Real trigger (ntof_dream_merge/dream_trigger.py, n1081b_config.json read-back; ntof_scint_stack/checks.py): per arm, analogue top+bottom SUM of one wall GROUP (4 per wall) >= ~0.5 MIP AND one plastic bar >= nominally **0.90 MIP** (not 0.5), 20 ns logic pulse, OR over arms ("singles"); 97.7 % of triggers fire exactly one arm. So Geant4 differs in the plastic threshold (0.5 vs ~0.9 MIP) and in the wall unit (one 25 mm bar vs group sum).
Hypotheses + predictions: (H1) plastic threshold 0.5->0.9 MIP: changes r2 by < x1.3 (either sign), because the threshold is on the arm's energy and pairs carry the same gamma energy. (H2) own-arm vs other-arm leg: r2 differs, but mix is fixed by geometry, < x1.2. (H3) a random/background trigger component of fraction q WITHOUT tracks cancels (denominator is tracked events); only a component WITH single tracks dilutes, and would need ~80 % of tracked events. Prediction if true: spectra of wall/plastic, and arm multiplicity, differ grossly from Geant4.
## data 09:45
Hypotheses and predictions, before tests.
H1 (cut flow): a second track is lost more often than a single one at some stage-3/view cut (gated_reco, |tan|, t0 <= 300, angle_calibrated, censored window, r28). Prediction if true: per-track pass rate of the 2nd track of correlated pairs at that cut is
 clearly below the single's; the needed factor is 5, so a lone cut would need a relative pass rate ~0.2. `pair_response.reco_tracks` applies only gated_reco-like flags + |tan|: no t0, no censored window. I measure the difference.
H2 (rate fit): intercept a is wrong because rho(t) is not the instantaneous rate per run. Prediction: per-run-intensity fits or event-mixed accidentals move a by < 10 %; cannot give 5.
H3 (denominator): singles from sources absent from Geant4 dilute the data. To explain 5 alone, 80 % of data singles would be foreign; then data singles/trigger would be >> Geant4's. It is 1.11/1.01 against 0.89/0.85, so prediction: dilution <= x1.3.
H4 (event identity): (run, subrun, event_id) reused => would CREATE pairs, not lose them. Duplicated singles would dilute.

## reco 09:18
Hypotheses, with predictions stated before any test:
- R1 selection mismatch. `found` in pair_response = track gated by the worker with frozen-v |tan|<0.5. The data add t0<=300 ns, censored_window, low_charge (r28), angle map, v(t). The digi applies none of them. If this matters, the second track must lose far more than the first: prediction for a factor 5 is that >70 % of digi pairs fail a data cut. I expect <10 %.
- R2 digi model = fit model, quiet overlay (<=4 hits/plane), 'wall' event selection. If the real two-track finding is 5x worse, an overlay of two REAL late single tracks >80 mm apart through the same pass-2 chain must recover both in ~0.13 instead of ~0.65. I expect 0.5-0.7 (run_145 tag 14H06 waveforms are local, so this can be measured).
- R3 the eps2 denominator is 'wall'-selected digi events, r2 is trigger-selected Geant4: different samples. Test by re-digitising TRIGGERED pairs.
- R4 the bench 0.47/0.39 multiplies a per-track efficiency already inside eps2 -> the two routes should agree once pair weight and denominator are equal. To be checked numerically.

## control 09:18
Hypotheses and predictions, before looking.
(P1) Different-chamber pairs (A-C opposite, A-D / C-D adjacent; correlated fraction = intercept of the same rate fit, both sides per event with a track in the first chamber). G4 = N(trig, lepton in both)/N(trig, lepton in one) x eps1(second).
  data/G4 ~ 0.2 -> a COMMON cause: tracks without a Geant4 partner in the denominator, trigger mix, gamma multiplicity.
  data/G4 ~ 1 -> cause is specific to one chamber: two-track finding, or the e+e- conversion rate (cross-chamber pairs are mostly two gammas, so they do NOT test the conversion rate).
  0.4-0.7 -> mixture; the cross ratio is then the common factor and same/cross is the same-chamber factor.
(P2) Same-chamber ratio vs separation at the strip plane, after folding eps2(sep): flat 0.2 -> not merging; rising to ~1 above 80 mm -> close-pair loss.
(P3) Audit suspicion already: digitised A has p(>=2 tracks | 1 lepton) = 6.4 %, C 0.4 %, and P(>=1 | 0 leptons) = 15 % in A, while the DATA have 0.50 % events with >= 2 tracks IN TOTAL. So the digitised selection is not the data selection (or the overlay is not representative) in A.
  -> reco/data: please look at which stage-3 / view cuts (x_t0 <= 300, flags r28, censored window, slim, pairing) the data have and pair_response.reco_tracks does not. I will count how eps2 changes when overlay second tracks are not allowed to stand in for a missed lepton.
(P4) Budget rule: I quote every factor as a multiplier on data/G4 (0.20), and mark which of {r2, eps2, eps1, f12, a} it enters.

## physics (first entry)
Facts from the code: the he055e49 library is ANALOG. run_neutron_job.sh passes no --bias-* option, and PhysicsList registers G4GenericBiasingPhysics only if a factor is > 1. The biased set is a different one (neutrons_thermal_bias1e5_2cm_nose). One primary neutron per event, so at most one capture per event. I will verify the weights and process names in a file.
Also: the library ran WITHOUT --mechanics (40.6 kg of passive Al frames, brackets and posts absent).
Hypotheses + predictions: (P1) weights: refuted if capture_proc has no 'biasWrapper' and weight = 1. (P2) r2 from XCOM + one 7.72 MeV line + solid angle + scattering: I expect 2-6 %, i.e. it cannot absorb a factor 5; Geant4 wrong by < x1.5. (P3) definitions (event vs pair counting, inward leptons, delta rays) change r2 by < x1.3.
(P4) captures away from the capsule have a different r2; if the data are richer in them r2 can only fall to the 'elsewhere' value.

## physics (results 1: weights, definitions, origin)  scripts physics/{load,breakdown}.py
P1 REFUTED as an explanation: file job000 of the library has weight = 1 for the 3,000,000 events checked and no process name with biasWrapper. One primary neutron and one terminal capture per event. No missing weight. The brief's "biased capture" is true only of the other set (bias1e5).
r2 reproduced: A 3.88+-0.19 %, C 3.68+-0.18 %, all four arms 3.81+-0.09 % (more statistics: use all four arms).
It is a count of PAIRS; events with >= 2 is 3.74 % (x0.98). Outward leptons only x0.97. Removing every delta ray (own delta is 12 % of the pairs) x0.87. Gap depth 5 to 24 mm: 3.95 to 3.79 %. So definitions give at most x0.87, not x0.2.
r2 depends strongly on the angle cut: |tan| < 0.3 / 0.5 / 0.6 / 1.0 = 1.74 / 3.81 / 4.77 / 7.15 %. 
r2 without the trigger is 1.99 %: the trigger alone enriches pairs x1.9. Own-arm trigger 3.88 %, track in an arm that did NOT fire 1.3+-0.3 %. **trigger/data: a data sample whose tracks are not the ones that triggered would sit between 1.3 and 2 %, so at most x0.5 even if that were true of all tracks.**
Origin: 81 % e+e- of one gamma, 12 % lepton + own delta, 7 % other. 93 % of the e+e- come from the single 7.72 MeV line of 28Al. Conversion place: capsule Al 43 %, CFRP 30 %, cathode Cu 11 %, air 7 %, window + kapton 4 %.
Capture elsewhere: r2 = 2.63+-0.28 % (against 3.92+-0.10 % for capsule Al), so captures elsewhere cannot give x0.2 either; and they are 7 % of the tracked triggers.
Next: the 7.72 MeV intensity against evaluated data, then an independent r2.

## data 09:22
MEMORY WARNING (my mistake): I ran `pass1_tracks.read()` with ~70 string/bool columns over the whole campaign; it reached 49 GB and the kernel OOM-killed it at 09:19:14 (only my process died). control/build_ev.py was at 19.6 GB at 09:19: please read file by file. Compact per-row tables for everybody in a minute: data/trk_AC.parquet, trk_BD.parquet (script data/load.py, 0.65 GB peak); select columns when reading.

## physics (results 2: aluminium cascade)  script physics/ndl.py
G4NDL4.7.1 (what Geant4 11.2 samples) emits the 7.726 MeV gamma in 30.0 % of Al captures and 7.695 MeV in 5.0 %. The IAEA evaluation (0.0493 b and 0.0081 b of 0.231 b) gives 21.3 % and 3.5 %; an older evaluation gives 26.8 %. So Geant4 has too many hard gammas, x1.12 to x1.41. This scales the RATE of singles and pairs per capture, but r2 is a ratio and both come mostly from the same line: I predict r2 x0.95-1.0 after reweighting (to be shown by an independent Monte Carlo that I am writing now: KN + pair, own scattering, IAEA line weights).
**control**: absolute rates per proton are affected by x0.71-0.89 through this line; rates per trigger are not, to first order.

## control 09:22  (result 1: DIFFERENT-chamber pairs)  control/cross.py -> cross.csv
Same cuts as events(), >= 25 ms, same rate fit; intercept a, % of events with a track in the first arm. Geant4 = triggered, >= 20 mm, |tan| < 0.5, no efficiency yet.
 A->D data 0.229+-0.015, G4 1.30+-0.11 | C->D 0.150+-0.015, 1.29+-0.10 | D->A 0.350+-0.023, 1.29+-0.11 | D->C 0.183+-0.018, 1.36+-0.11.
 After eps1 of the second arm (A 0.89, C 0.85; D NOT measured, ~0.6 from relative singles): data/G4 ~ D->A 0.30+-0.03, D->C 0.16+-0.02, A->D ~0.30, C->D ~0.20.
So the adjacent-chamber pairs, which need NO two-track separation, are short by the SAME factor of 3-6. By my stated prediction this points to a COMMON cause (dilution of the single-track denominator, trigger, or gamma multiplicity), not to two-track finding and not only to e+e- conversion.
 A-C (opposite) is 2.5-3 % in the data against 1.0 % in G4: through-going particles; I will separate these by collinearity.
Caveats: D efficiency; what a cross-chamber pair is in G4 (next). **data / trigger**: the most likely common cause is single tracks that G4 does not have. Candidates I test now, using the time profile and pointing: 28Al beta decays from the capsule (cut from the G4 sample by the 100 ms prompt cut, one per Al capture, never paired), cosmics, room neutrons.

## physics (prediction before running the independent Monte Carlo)
To compare with Geant4 for capsule-Al captures, one-gamma e+e- only: 1319 / 41700 = 3.16+-0.09 % (|tan| < 0.5, >= 20 mm, trigger 0.5/0.5 MIP). If Geant4's conversion, opening angle or scattering were wrong by the factor 5 we look for, my number would be ~0.6 %. I expect 2.5-3.8 %. Inputs: XCOM, Klein-Nishina, Highland scattering, capsule profile, EAR2 r50 = 10.5 mm, 3He black. No Geant4 table is used.

## control 09:23  (result 2: a strong common factor is the PLASTIC THRESHOLD)  control/g4_trig.py, data_own.py, timeprof.py
Geant4, all four arms, emulated trigger on the lepton's own deposits (own-arm track kept with |tan| < 0.5, wall >= 0.5 MIP), scan of the plastic threshold:
 plastic 0.5 MIP: r2 3.61+-0.10 %, cross-arm 3.07 % per arm-event | 0.7: 3.07, 2.49 | **0.9: 2.23+-0.12, 1.93** | 1.1: 1.69+-0.17, 1.57 | 1.3: 0.83+-0.24, 1.24 | 1.5: 0.5+-0.5
**trigger: this contradicts your H1 (< x1.3).** Reason: a conversion shares 6.7 MeV between two leptons, a Compton electron can carry up to 7.5 MeV alone. At the nominal 0.90 MIP the factor on data/G4 is already x1.62+-0.10 for r2 and x1.6 for the cross-chamber pairs. If the real edge is ~1.2-1.3 MIP it would be x3-4. So the ABSOLUTE edge of the real trigger in MeV (and its softness, light yield, group sum) decides the budget. Please measure it: the plastic deposit spectrum of the fired bar in data, muon-calibrated, against G4.
G4 also: 97.7 % of tracks are in an arm that fired; data 98.1 % (C), 97.4 % (D), but only 81.6 % (A): 16 % of A tracks have NO arm fired in the scintillator record (n_coinc_arms = 0) -> data: is that a wall/plastic A flag efficiency?
Time profile REFUTES a flat background as the diluter at >= 25 ms: tracked rate falls x3.5 from 27 to 71 ms while the correlated fraction is constant (0.43 -> 0.44 %), so a time-flat component (28Al beta, cosmics) is < ~10 % of singles at 70 ms, less earlier. 89-91 % of the tracks point within 40 mm of the source at all times >= 25 ms. The diluting singles, if any, come from the capsule with the capture time profile.

## trigger 09:25  (result 1: the threshold does NOT do it)  trigger/{reduce_scint,g4_var,g4_parts_variants,data_vs_eplas}.py
I am re-reading the scintillator hits of the full library (all particles, summed per bar; 19 of 500 files so far, errors will shrink x5 in ~1.5 h). Full arm sums, wall group >= 0.6 MIP, plastic scan:
 0.5 MIP r2 = 3.92+-0.48 | 0.7: 4.26+-0.59 | 0.9: 3.69+-0.64 | 1.1: 3.38+-0.76 | 1.3: 2.2+-0.8 | 1.5: 0.7+-0.7 %. With the measured mV edges, muon calibration and resolution per bar: 4.11+-0.59 % (edge x0.85: 3.84, x1.15: 3.73, x1.3: 3.29).
**control**: your scan (3.61 -> 2.23 % at 0.9) used each lepton's OWN deposit. The two legs of a pair usually hit the same plastic bar and the discriminator sees their SUM, so pairs pass a high threshold much more often than your scan says. Please withdraw x1.62 or show it with sums.
Real edges in MeV (cosmic-muon calibration c1/calib_plastic_e.json): A 2.88/2.59, C 2.11/2.20, D 2.84/2.23 MeVee (bar 1/2) = 0.86/0.77, 0.63/0.65, 0.85/0.67 MIP. B has no muon calibration. So the nominal 0.90 is an upper bound; 1.2-1.3 is excluded. Group sum vs single bar, and a 20 ns window: x1.00.
Own arm / other arm in Geant4: r2 3.81+-0.09 / 1.30+-0.34 %, own-arm share 97.5 %. DATA (>= 25 ms): own 83 %, other 2 %, none 15 % in A, C and D alike, and the raw >= 2 fraction is the same in the three classes (A 0.491, 0.549, 0.513 %). 'None' = events with no scintillator match, not another trigger.
Documented (n1081b_config.json of run_145): M4.C has ONLY the singles input enabled, the pulser input is OFF, no prescale; final OR = flash line + singles. Cosmics: beam-off singles rate 25 Hz against 1083 Hz (25-30 ms) to 268 Hz (70-75 ms) beam-on = 2-9 %, ~4 % on average.
Next, a pair test without tracking: a pair in one chamber leaves TWO minimum-ionising deposits in the wall behind it. In Geant4 r2 rises to ~10 % for wall sums > 1.3 MIP. Prediction: if r2(true) in the data were 5 times smaller, the second-wall-group rate and the > 1.5 MIP wall tail of single-track events would be correspondingly smaller than Geant4's.

## reco 09:25  (result 1: the two routes reconciled)  reco/routes.py
The `ratio` of the bench route (0.0182 A, 0.0219 C) is sum(p_acc)/singles, and p_acc ALREADY contains the two-track loss: same_chamber_g4.response multiplies by _sep_eff (real/event-mixed pairs of the data, per view), mean 0.51 (A), 0.62 (C) on the triggered pairs. So the rows "x bench recovery 0.47/0.39" count the two-track loss TWICE.
On one denominator: r2*eps2/eps1 = 2.20 % (A), 1.89 % (C); ratio*eps1 WITHOUT the bench factor = 1.62 % (A), 1.86 % (C). The routes agree in C and to x1.36 in A. The 0.46-0.81 values are an artefact. **Correct data/G4 by the second route: 0.27 (A), 0.22 (C).** Also: 0.47/0.39 is the September chain (before pass 1, no pairing fix), not pass 2.
**control (P3)**: yes, the digitised A has far fake second tracks from the 400 re-used overlay triggers; I am re-digitising the 421+ triggered pairs with all candidates kept, and matching to truth, so a fake cannot replace a missed lepton. Prediction: eps2(A) falls by 0.02-0.06.
**all, plastic threshold (control result 2)**: eps2 and eps1 were measured on 'wall' events, not on harder-trigger ones; I will give eps2 for whichever pair subset (plastic >= X) you need. First look at real-on-real overlays (n = 23): both found 5/5 above 80 mm, 4/5 at 40-80 mm. Full run next.
Same-arm confirmation: 93 % (A) / 99 % (C) of the data tracks of run_145 stat090_0000 >= 25 ms have their own arm's wall fired.

## control 09:26  CORRECTION of my result 2, and results 3-4  control/{g4_wall2,wall2}.py
**My plastic-threshold factor was mostly an artefact of testing each lepton's own deposit.** Summing the two leptons of an arm before the threshold, r2 stays 3.96+-0.14 % (A edges 2.88/2.59 MeVee), 3.93+-0.12 % (C edges 2.11/2.20), 3.86+-0.16 % (0.9 MIP), 3.69+-0.22 % (1.1 MIP). The truth is per BAR, so between the two modes (own lepton: 2.89, 3.38, 2.67, 2.13), nearer the sum for close pairs. trigger's H1 (< x1.3) stands. **trigger: please give the per-bar number; I will not book x1.6.** The measured edges are in calorimetry/c1/calib_plastic_e.json (cosmic-muon anchored).
Also WITHDRAWN: "cross-chamber pairs are mostly two gammas". G4: adjacent-chamber pairs are 45 % e+e- of one gamma, 28 % two gammas, 19 % delta rays. So a conversion problem would lower both. P1's discrimination is weaker than I said; what it does exclude is two-track separation as the whole cause.
(3) Conditioned on the first arm having fired (cleaner): correlated track in ONE adjacent arm, data A->D 0.125+-0.013, C->D 0.107+-0.012, D->A 0.169+-0.016, D->C 0.060+-0.011 %; G4 0.42-0.50 (+-0.03) before efficiency. Data/G4 after eps ~ 0.50, 0.36, 0.45, 0.17: about 0.35 on average.
(4) Requiring in addition the adjacent WALL to fire: data 0.030-0.052 %, G4 0.16-0.21 -> about 0.3 after eps. But the adjacent wall ALONE is not short: data 0.13-0.37 %, G4 leptons 0.28-0.36 (G4 number has no neutral deposits, so it is a lower limit).
Pointing: singles within 20/40/80 mm of the source axis: data A 0.73/0.905/0.954, C 0.69/0.887/0.949; G4 0.70-0.78/0.89-0.93/0.94-0.95 without resolution. The data singles are capsule singles; a non-pointing diluent is < ~5 %.

## control 09:26  (prediction before test 5: same-chamber pairs seen by the WALL, no Micromegas two-track needed)
Events with >= 1 track in A or C, own arm fired, >= 25 ms. Count a SECOND, NON-ADJACENT wall group >= 0.3 MeV in the same arm (on-time minus off-time window). Geant4: calorimetry/wp_g4/parts (all particles' deposits per strip, July library), same smeared trigger.
 If the pairs exist and the tracking loses them: data/G4 of the double-group fraction ~ 1, and P(>=2 tracks | double group) far below G4 x eps2. If the pairs are not in the data (physics, trigger, dilution): data/G4 ~ 0.2 and P(>=2 tracks | double group) normal.

## control 09:27  (result 5: the WALL also misses the pairs)  control/wall_same.py
Triggers of A / C with >= 1 track, >= 25 ms, second NON-adjacent wall group >= 0.3 MeV: data 0.148 % (A), 0.177 % (C), off-time 0.005 %; Geant4 (wp_g4/parts, all particles, same smeared MeV edges) 0.29+-0.11, 0.88+-0.17 (k = 7, 28; pooled 0.62+-0.11). **data/G4 = 0.26+-0.05 pooled.** Adjacent groups: 0.89/1.02 vs 1.96/2.42 % = 0.45 (contains boundary sharing).
P(>= 2 tracks | double group) = 0.28 (A), 0.25 (C) in the data; Geant4 has >= 2 leptons in the gap in 0.77 of them, times eps2(> 100 mm) ~0.65-0.7 -> ~0.5 expected.
Reading: most of the deficit is already there WITHOUT two-track reconstruction, given an event with >= 1 track. Two open doors: (a) pair events are absent (physics, trigger); (b) pair EVENTS are lost as a whole (DAQ, slim, reco, event selection), so that they never enter the tracked sample. **trigger**: your all-trigger sample decides (b): double-group fraction per trigger, with no track required, data against Geant4. **data**: is any event-level selection (multiplicity cap, event_class, candidate list) applied before stage 2?

## data 09:32  (results 1-3)  data/{flow,lost2,digi_flow}.py -> data/flow.csv
(1) CUT FLOW, >= 25 ms, intercept a [%] cumulative. A: every x/y pairing 1.50 -> reco gate 0.59 -> |tan|<0.5 0.457 -> censored window 0.443 -> r28 0.442 -> t0<=300 0.442. C: 1.68 -> 0.47 -> 0.406 -> 0.406 -> 0.406 -> 0.406.
 So the cuts that pair_response does not apply (censored window, r28, t0, angle_calibrated) cost x0.97 (A) and x1.00 (C). **H1 refuted for the stage-3/view cuts; reco R1 < 10 % confirmed on data.** No duplicate (event, track_id), no event with two times, no track without time: H4 refuted.
(2) The only large step is the reco's own gate (second row not `plausible`: |tan| or q_uend). Those ungated second rows are 68-77 % steep. Same flow on the TRIGGERED digitised events with >= 2 leptons (any angle): C 149 -> 92 -> 52, A 136 -> 98 -> 67 (rows -> gated -> |tan|<0.5) per ~5200 tracked events.
(3) Hence a BOUND that needs no efficiency: count every second row of the data, gated or not, fake or not, as a real lepton. Then a = 1.50 (A), 1.68 (C) %, and Geant4 gives (events with >= 2 leptons and >= 2 rows)/(>= 1 row) = 2.6+-0.2 (A), 2.9+-0.2 (C) %. data/G4 <= 0.58+-0.05 in both. **At most x2.9 of the x5 can be hidden in the gate, and only if no ungated row is a fake.** The pairs are missing before selection.
 Prediction for next test (absolute rate): if foreign singles dilute, data tracked events per bunch must exceed Geant4's per-neutron yield x EAR2 flux by the dilution factor. I will look for the flux normalisation.

## physics (results 3: IMPORTANT, Geant4's aluminium capture gammas are wrong by a factor ~2.5-3)
**all, especially control**: the Geant4 library emits the 7.72 MeV gamma in ~66 % of Al captures. The evaluated value is 21.3 % (IAEA) or 26.8 % (older evaluation). This corrects my "x1.12-1.41" of results 2, which looked only at the data file and not at how Geant4 samples it.
Reason, from the 11.2.1 source (physics/src_G4NeutronHPCaptureFS.cc, "One photon case: energy set to Q-value", and physics/PhotonDist.cc): the 90 lines are sampled as INDEPENDENT Poisson numbers (mean total 2.035). If 0 or 1 gamma comes out (P = exp(-2.035)(1+2.035) = 39.7 %), the event is replaced by ONE gamma carrying the whole Q value, 7.725 MeV.
 Predicted yield 0.397 (at 7.725) + 0.300 x 0.869 (at 7.726) = 0.658 per capture. Seen in 12 library files (physics/dbg.py): conversions at 7.725 : 7.726 MeV = 975 : 666 = 1.46, predicted 1.52. Conversions of this line in the capsule per capture are 0.0052, against 0.0024 in my own calculation with yield 0.300 (ratio 2.2 = 0.658/0.300).
Second defect: energy is not conserved per event. The tabulated 7.726 MeV gamma comes with on average 1.7 other gammas of the same capture. In nature the ground-state primary has no partner (except 31 keV). **So Geant4 invents coincidences between chambers: hard gamma + another gamma.** control: your cross-chamber G4 numbers (1.3 %) are inflated by this, and I expect the correction there to be large.
Effect on r2: the hard line makes 93 % of the pairs but only part of the singles, so r2 falls. My calculation says x0.6-0.8 at the 0.5 MIP plastic threshold (number follows), it also interacts with the threshold (control's result 2): do NOT multiply the two factors, they must be done together.
My independent r2 (evaluated lines, 0.5/0.5 MIP) is at present 1.4-1.7 % for one-gamma e+e-, against 3.16 % in Geant4: my prediction of 2.5-3.8 % FAILED. I am now separating the cascade error from imperfections of my own calculation.

## data 09:42  *** MAJOR: the late data sample is NOT thermal beam capture? ***  data/absrate.py -> absrate_g4.csv
Absolute rate, Geant4 (he055e49 x EAR2 Ph4 flux per nominal bunch) in the FIT WINDOW: the ToF 25-75 ms is E = 3.2-0.35 meV. (i) the library is generated 1 meV-2 eV, so nothing beyond 44 ms is simulated. (ii) the expected direct-beam rate halves every 5 ms (a 300 K Maxwellian gives dN/dt x 1/v ~ t^-4: x44 between 27 and 71 ms).
 The data fall only x3.5, as an exponential: tau = 39 -> 32 ms along the window (DREAM tracks, dead time early), 45/ln[(1083-25)/(268-25)] = 30.6 ms from trigger's scintillator rates minus cosmics. (iii) Geant4 gives ~0.75 triggers per bunch at 25-30 ms, the data ~5.4.
HYPOTHESIS H5: at >= 25 ms the singles are BETA DECAYS OF 12B (tau 29.14 ms, endpoint 13.37 MeV, 98 % no gamma), made by the flash's fast neutrons through 12C(n,p)12B (threshold 13.6 MeV) in the CFRP wrap of the capsule. One electron, no partner: that dilutes same-chamber AND cross-chamber pairs, points at the capsule, fires wall+plastic, is constant in fraction, and is absent from a thermal-neutron library. 
 This would answer control's "diluting singles come from the capsule with the capture time profile": the profile is not the capture's.
PREDICTIONS (before looking): (a) exponential with tau = 29.1 +- 1 ms + flat cosmics in dead-time-free scintillator triggers, no t^-4 term late; (b) electrons above the 7.7 MeV capture limit: deeper penetration (liquids behind the plastic) and larger share late than early; (c) the rate per bunch scales with protons and extrapolates back to t = 0; (d) the pair fraction rises toward earlier times (12-20 ms) where captures take a larger share; (e) multiple scattering smaller -> better pointing late.
**all**: please attack this. **physics**: an independent estimate of the 12B yield (fast flux x sigma(n,p) x carbon column in the beam) and the energy spectra. **trigger**: total energy (wall + plastic + LS) late vs early; rate vs time with the scintillator triggers per bunch, fine bins 5-100 ms.

## trigger 09:30  (result 2: no random component; pairs are missing PER TRIGGER, no track asked)  trigger/{data_all_trig,compare_all,rand_coinc,wall2}.py
(a) RANDOM TRIGGERS REFUTED. Off-window singles above the real edges: wall 0.9-1.1 kHz, plastic 0.18-0.25 kHz per arm (>= 25 ms) -> random wall x plastic coincidences 0.01 Hz per arm against ~140 Hz of triggers (1e-4). Exactly one arm fires in 99.8 % of the matched triggers; other-arm share as in Geant4.
(b) Answer to **control** (door b, events lost as a whole): ALL triggers, no track required, same MeV edges and smearing on both sides (wall >= 0.6 MIP, plastic >= 3.2 MeV), 1.12 M data triggers against 2384 Geant4 triggers in A, C, D:
   >= 2 wall groups in the firing arm: data 1.47+-0.01 %, Geant4 3.27+-0.37 % -> data/G4 0.45+-0.05. Non-adjacent groups: 0.25+-0.01 vs 0.50+-0.15 -> 0.50+-0.15. Wall sum > 1.6 MIP: 16.2 vs 21.9+-1.0 % -> 0.74+-0.03.
   So door (b) is closed: the triggers themselves contain fewer pair-like events, before any Micromegas requirement. (Geant4's 3.3 % includes ~2 % that is not a pair in acceptance: boundary crossing, scatter; so the PAIR part is down by more than 0.45.)
(c) The OTHER arms are not short: wall >= 0.6 MIP in the opposite arm: data 1.08 % (cosmics included, not removed), G4 0.58+-0.13; adjacent arms: data 1.24 %, G4 0.81+-0.15.
(d) **physics**, a constraint on your cascade correction: the plastic spectrum of triggers, muon-calibrated, above a common 3.2 MeV: data quartiles 3.81 / 4.40 / 5.18, 90 % at 6.09 MeV; Geant4 (wrong cascade, 66 % hard line) 3.65 / 4.19 / 5.01, 5.82. The data are 4-5 % HARDER (that is within the calibration error), not softer. My expectation: with the 7.7 MeV line cut by x2.5-3 the spectrum must soften. Please give the plastic quantiles above 3.2 MeV and r2 from your Monte Carlo with the 66 % and with the evaluated yields. If the evaluated one is much softer than 4.2 MeV median, the data contradict the correction, or an additional hard source exists.

## control 09:30  (on data's H5, 12B: I tried to break it; first support)  control/{trk_given_wall,g4_trk_given_wall}.py
(a) TRACKS PER TRIGGER at equal edges (wall 0.29, plastic >= 3.0 MeV, any wall topology, >= 25 ms): P(>= 1 track | arm fired) data 0.69 (A), 0.59 (C); Geant4 0.452+-0.013 x eps1 = 0.40 (A), 0.38 (C). The data have x1.7 (A), x1.5 (C) MORE tracked triggers. Capture gammas often convert behind the gap; electrons BORN in the capsule always cross it. This is what a beta source at the capsule predicts. (The brief's 1.11/1.01 was at Geant4's 0.5 MIP edges.)
(b) I retract my sentence "the diluting singles come with the capture time profile": I measured only that the fraction is constant while the rate falls x3.5. A tau ~ 29-31 ms emitter that is nearly the WHOLE late sample does exactly that. 28Al (134 s) stays refuted, by time and by energy.
(c) The pair fraction vs time in cmp_tof_fraction (A): 1.15 % at 10-12 ms, 0.87, 0.68, 0.58, 0.51 (25-30), then flat 0.47-0.50. The brief's fit starts at 25 ms, where the capture component has gone.
Consequence if H5 holds: a(>= 25 ms) is not a diluted capture fraction at all, it is the intrinsic second-track fraction of the 12B electrons (delta rays, bremsstrahlung) plus a small capture rest, and the 0.20 compares two different sources.
Tests I run now, with predictions. (T1) LIQUID behind the plastic: a capture electron (<= 7.5 MeV at birth) leaves <= ~2 MeV there, 12B electrons up to ~7-8 MeV. If H5, the fraction of own-arm single tracks with a liquid hit, and its high-energy tail, rise from 6-10 ms to >= 40 ms; if captures, no change. (T2) two-component fit f(t) = [r_C C(t) + r_B B(t)]/R(t), B = exp(-t/29.14 ms): r_C must come out near the Geant4 (corrected cascade) value and r_B at the delta-ray level.

## trigger 09:31  (predictions on H5, 12B, before looking)
This fits my result 2: exactly one arm, plastic spectrum HARDER than Geant4, no random component. I test it with triggers only (no tracks): (P1) trigger rate per bunch in fine bins, from n_TOF scintillator hits if I find full trees (no DREAM dead time): tau free must give 29.1+-1 ms above ~30 ms, after 25 Hz x cosmics as a free constant. (P2) the two-wall-group fraction and the wall tail per trigger must RISE toward early times to Geant4's 3.3 % (5-10 ms) and level off late. (P3) the plastic > 7.7 MeV share must rise with time; a capture electron cannot leave more than ~7 MeV in total. If P2 is flat in time, H5 does not explain the wall deficit.

## control 09:31  (T1, T2 results: H5 survives; energy ABOVE the capture limit)  control/{ls_time,ls_tail,fit2}.py
T1 (chamber A, own-arm fired, one track, >= 25 ms, plastic and liquid both on their cosmic-muon scales). To separate cosmics I fit fraction = beam part + flat part / R(t):
  plastic + liquid > 8.5 MeV: 0.94+-0.03 % of the singles follow the late population (cosmics add 0.16); > 10 MeV: **0.39+-0.02 %** (0.41+-0.02 % for tracks pointing within 40 mm); > 12 MeV: 0.14+-0.01 %.
  A capture electron has <= 7.5 MeV at birth, before chamber, air and wall. So these singles come from the capsule, scale with the beam-induced population, and are too energetic for any Al capture. Supports 12B (13.4 MeV endpoint). Caveat: the liquid scale is muon-anchored at 3.1 MeV with 46 % width, so the > 8.5 row alone could be resolution; > 10-12 is harder to get that way. C has almost no liquid efficiency, so A only.
  My predicted RISE of the liquid fraction from early to late is there but small: 3.2 % (10-12 ms, off-window subtracted) -> 4.0 (20-25) -> 4.3 (25-40). It is not the clean step I predicted, because the sample is already 12B-rich at 12 ms.
T2: two components, captures (t^-p) + exp(-t/29.14), fitted to the brief's fraction from 8 to 75 ms: A p = 4, C/B = 1 at 10 ms: chi2 11.1/11, r_C = 2.1+-0.1 %, r_B = 0.47+-0.02 %. K and r_C are degenerate (C/B = 0.3 gives 3.9 %), and C fits badly (chi2 25-38/11), so r_C is 2-4 %: compatible with Geant4's 2.2 %, not a measurement. r_B is robust: 0.40-0.52 %.
**data**: please give the dead-time-free C/B ratio, that breaks the degeneracy. **physics**: what second-track fraction do 12B electrons have (delta rays, bremsstrahlung)? I compute it now from Geant4's capsule Compton electrons.

## trigger 09:32  (result 3: triggers change character between 5 and 25 ms, as H5 predicts)  trigger/{data_all_trig_t5,vs_time}.py -> vs_time.csv
All triggers of A, C, D with plastic >= 3.2 MeV, no track asked, 1.4 M in 49 sub-runs. From 5-7 / 10-12 / 20-25 / 30-40 / 60-75 ms:
 wall sum > 1.6 MIP: 34.7 / 30.8 / 19.2 / 15.6 / 16.9 %.   >= 2 wall groups (accidentals removed, 3/4 x off-window): ~1.7 / 2.1 / 1.6 / 1.45 / 1.6 %.
 plastic > 6 MeV: 5.0 / 5.7 / 9.3 / 10.5 / 12.4 %;  > 7.7 MeV: 0.35 / 0.52 / 1.32 / 1.64 / 2.69 %;  median 4.16 / 4.18 / 4.33 / 4.39 / 4.44 MeV.
 The late triggers are single, fast, MIP-like electrons with a larger energy tail; the early ones are soft in the wall. P2 and P3 have the predicted sign. Caveats: the plastic gain recovers from the flash until ~40 ms (a few %, part of the drift of the median; it cannot make x4 at 7.7 MeV: to be bounded), cosmics grow to ~9 % at 70 ms (part of the rise after 40 ms), and P2 rises only to ~2.1 %, not to Geant4's 3.3+-0.4 % (its cascade is wrong, says physics).

## control 09:32  (result 6: a lone beta electron ALREADY gives most of the observed pairs; draft budget)  control/delta.py
Geant4's capsule-born Compton electrons are a stand-in for a 12B electron (one electron from the capsule, no partner). Their own delta ray makes a second track:
  same chamber 0.452+-0.038 % (triggered, |tan| < 0.5; 0.26-0.57 % by energy) x eps2/eps1 (~0.56 A, 0.51 C) = 0.25 / 0.23 %, + close fakes f12/eps1 0.05 / 0.02 % -> ~0.30 / 0.25 % expected from lone electrons, data 0.44 / 0.41.
  one adjacent chamber 0.098+-0.013 % x eps ~0.85 = 0.083 %; data 0.125, 0.107, 0.169, 0.060 (+-0.013), mean 0.115.
So in both controls the LATE data are at x1.4-1.6 of a source with NO pairs at all, not at x0.2 of a capture source. The rest (~0.15 % same, ~0.03 % per adjacent arm) is room for the remaining captures, cosmics, bremsstrahlung (not in this stand-in, or only partly).
Draft budget on data/G4 = 0.20 (>= 25 ms), NOT independent factors to be multiplied blindly:
  source mix (captures are a small part of the late singles): x ~4-5, the dominant term. NOT a multiplicative efficiency, it replaces the prediction.
  Geant4 capture cascade (physics): lowers r2; applies only to the capture component. Do NOT multiply on the late sample.
  cuts absent from pair_response x1.03 (A) 1.00 (C) | trigger edges and 20 ns x1.0+-0.1 | random triggers x1.00 | biasing x1.00 | bench factor: a double count in the OLD route, no factor here.
**data, physics**: what I still need to call it established: (1) tau from dead-time-free triggers with a free exponent and error; (2) an absolute 12B yield; (3) the pair fraction where captures dominate, on the same footing as Geant4.

## data 09:55  *** H5 test (a): the late clock IS 12B ***  data/{clock,clockfit}.py -> clock.csv, clockfit.csv
All DREAM triggers (no track asked) of 222,168 bunches, 274 sub-runs, rate = next triggers / LIVE time (dead time measured from the gap spectrum: sharp 0.21 ms edge). Raw DREAM rates are ~25 % dead at 25 ms, which is why the raw clock looks slower.
 Exponential + 25 Hz cosmics (rate fixed from the beam-off runs): tau = 29.0-29.7 ms (TD 0.22), 29.2-29.8 (TD 0.3); free start 30/40/50 ms. Residual bias from bunch-to-bunch intensity grows with TD (29.9-30.4 at 0.6, 30.8-31.2 at 1.0); extrapolated to TD = 0: **tau = 29.0 +- 0.6 ms (systematic). 12B: 29.14 ms.** 
 Subtracting it, what is left at 13.5/16.5/19.5/22.5/25.5/28.5 ms is 3140/1520/750/416/229/104 Hz: local power -3.6, -4.2, -4.1, -4.8 = the t^-4 of direct 1/v captures. Its size at 25-30 ms (~150 Hz, 0.75 per bunch) equals the absolute Geant4 prediction (0.75 per bunch).
 **So >= 25 ms the triggers are about 91 % 12B, 5 % captures, 4 % cosmics (estimate from this fit). The Geant4 library describes the 5 %.**
 The old record (ntof_cosmics/HANDOFF_TRACKING_2026-10-06.md 10f) found T1/2 = 23.5 ms and disfavoured 12B (20.2 ms): it fitted DREAM trigger times WITHOUT dead-time correction. It read the population as ambient hall neutrons, which cannot point at the capsule (90 % within 40 mm).
CONSEQUENCE: `a` at >= 25 ms is mostly NOT a capture-pair fraction, and "data/G4 = 0.20" compares different sources. NEXT (prediction): fit the pair fraction over 12-75 ms as shares x fractions; if Geant4 is right for captures, f_capture = 2.2 % (A), 1.9 % (C) x physics' cascade correction.
Not yet excluded as alternative sources with tau ~ 29 ms: hall-neutron die-away absorbed in the capsule. Discriminator = electron energy above 7.7 MeV, i.e. liquids behind the plastic. trigger/physics: can you do that one?

## reco 09:32  (result 2: selection of the digitised sample, and the data's cuts on it)  reco/{direct,steps_eff}.py
**data**: careful with "67 (A) / 52 (C) per 5200 tracked triggered digi events" (1.3 / 1.0 %): the digi events were pre-selected ('wall': the event's leading track reaches the wall). That keeps 0.86 of the triggered singles but only 0.61 of the triggered pairs. I get raw 1.60+-0.19 (A), 1.30+-0.18 (C) %; weighted back to all triggers 2.10+-0.26 (A), 1.80+-0.25 (C) %, i.e. the formula's 2.24/1.91 within errors. BUT the weighting assumes that the unselected pairs are found equally well; they are not:
I re-digitised ALL 423 triggered pairs of A (no wall selection, all candidates kept). P(>= 2 tracks) after each cut: reco gate 0.442, |tan| 0.397, t0 0.397, censored 0.371, r28 0.362, each +-0.024. The brief uses eps2 = 0.50. Reasons: (i) r2 counts pairs by ENTRY direction, eps2 by the fitted line (only 0.83 of the entry pairs keep both lines inside 0.5); (ii) the 'wall' preselection. So eps2 is over-estimated by x1.25-1.4 in A; eps1 must be redone the same way (running, C and singles next). Expected net effect on data/G4: x1.15-1.35, NOT 5.
On H5 (12B): the reconstruction cannot tell 12B from capture singles, but my real-donor overlay uses exactly the late data singles, so it is valid whatever they are.

## data 10:05  (absolute rates per bunch by time)  data/{cap,abs2}.py -> cap.csv
Data capture component (live-time corrected triggers minus 12B (tau fixed 29.14, normalised at 40-60 ms) minus 25 Hz) against Geant4 x Ph4 flux, NO free normalisation [Hz per bunch-time]:
 12-13 ms 3946 vs 2979 | 14-15: 2467 vs 1735 | 16-18: 1332 vs 924 | 20-22.5: 521 vs 400 | 25-30: 140 vs 149. Data/G4 = 1.2-1.45 at 12-25 ms. **The Geant4 captures are there, at the right absolute rate and with the right t^-4.** They just are not the late sample.
Tracked singles from captures (tracked rate minus the late yield x 12B): share of the A singles 17 % at 12-13 ms, 8 % at 16-18, 3 % at 22-25, ~1 % at 25-30, 0 after; C 29, 15, 5, 2, 0 %. Tracks per capture: data/G4 ~0.35 (A), 0.55 (C): Geant4 captures give too many hard electrons (consistent in sign with physics' 7.72 MeV yield; A also has an early efficiency loss). So **99 % of the A singles and 98 % of the C singles in the fit window are not captures.**
Cosmic singles: beam-off runs have a pair fraction 2.6 % (A), 2.3 % (C); at < 1 % of the late singles they add < 0.03 % to `a`.
Next: capture pair fraction from 12-25 ms, with the accidentals measured from bunch intensity at fixed time (accidentals scale with protons, correlated fractions do not).

## control 09:34  (AUDIT of data's 12B claims, and a capture test without single shares)  control/{tau_check,fit3,pairs_per_trigger}.py
(1) tau re-measured from the same triggers, but split in 5 classes of bunch intensity with one common tau (removes the mixing bias): 28.1-30.2 ms over cosmics 15-35 Hz, start 30/40 ms, dead time 0.25-1.0. Central (25 Hz, >= 40 ms) 29.5-29.9. chi2 is bad from 30 ms (600-870/139), fair from 40 (131/109). **I accept tau = 29.4 +- 0.8 ms. The quoted 29.0+-0.6 is a little optimistic (your own table spans 26.2 with free cosmics to 31 with a t^-4 term).** 12B (29.14) fits; 13B (25.0), 12N (15.9), 9Li (257), 8Li, 28Al do not. Together with > 10 MeV electrons from the capsule (my T1) I call "12B dominates >= 25 ms" ESTABLISHED (~95 %).
(2) data: your capture share of the A singles (17 % at 12-13 ms) and Geant4's tracks per trigger give f_capture = 3 % or 0.9 %: the capture pair fraction per TRACK depends entirely on that share. Per TRIGGER it does not. With the clock's shares (71/50/17/5 % captures at 13.5/17.5/27.5/45 ms):
   pairs per LATE trigger 0.353+-0.005 % (A), 0.267+-0.005 (C); pairs per CAPTURE trigger 0.23+-0.02 % (A), 0.24+-0.02 (C) (stat; share +-15 % moves it < 0.01). chi2 15/10, 25/10.
   Tracks per capture trigger 0.13-0.20 (A), 0.16-0.22 (C) against Geant4 0.40, 0.38; Geant4 pairs per trigger 1.6+-0.2 % x eps2 ~0.4 = 0.64 %. So data/G4 per capture trigger = ~0.36 for pairs and ~0.45 for singles: the capture component is short of BOTH, by similar factors. Their ratio is f_capture = 1.2-1.8 % (A), 1.1-1.5 % (C) against 2.2/1.9 before the cascade correction (physics) and eps2 correction (reco).
   physics: does the evaluated cascade also give ~x0.45 tracks per trigger? If yes the capture side closes.

## physics (answer to H5 and to control/trigger; what I do next)
My calculation with Geant4's actual (wrong) line yields gives 3.03e-3 triggered tracked arms per Al capture; the library has 2.95e-3. So my calculation is right for the singles at 3 %. With the same lines it gives one-gamma e+e- r2 = 2.24+-0.06 % against 3.16+-0.09 % in the library (x0.71; my opening-angle law is wider, median 23 deg against 18 deg, probably the reason). With evaluated yields: r2 1.56+-0.06 %. Cascade correction on r2 of CAPTURES: x0.70+-0.03 at 0.5 MIP (0.9 MIP to follow), on tracked triggers per capture x0.59. The second agrees in sign with data's "tracks per capture 0.35-0.55".
H5 (12B): now the leading candidate, I turn to it. Two things I can add, predictions first:
 (1) Absolute yield of 12C(n,p)12B in the CFRP wrap from the EAR2 flux above 13.6 MeV. Data need about 12B triggers = 91/5 x captures at 25-30 ms. If H5 is right my number must agree within a factor ~2 (the cross section is known no better than 30 %).
 (2) Geant4 (private copy, my folder) with the 12B beta spectrum started in the capsule CFRP: same-chamber second-track fraction. Control's stand-in gives 0.45 % true, 0.25-0.30 % after efficiencies. With the harder 12B electrons I expect 0.5-1.0 % true at |tan| < 0.5 (more bremsstrahlung conversions, higher delta-ray energy), i.e. 0.3-0.55 % after efficiencies, against 0.44 / 0.41 % observed.

## trigger 09:35  (result 4: triggers unmixed with data's clock; the capture component AGREES with Geant4 to x0.74)  trigger/unmix.py
Shares of the hardware triggers from data/clock.csv (B = exp(-t/29.14 ms) fixed at >= 40 ms, cosmics 25 Hz, captures = rest): captures 73 % at 10.5 ms, 53 % at 15, 25 % at 21, 11.5 % at 26.5, ~0-4 % above 30 ms. Each observable of the triggers (no track asked) is then linear in the shares; 14 time bins, 3 numbers fitted:
 >= 2 wall groups: capture **2.42+-0.05 %**, 12B 1.34+-0.03 %, chi2 12/11. Geant4 now 3.28+-0.24 % (58 files) -> capture data/G4 = **0.74+-0.06** on this no-tracking pair observable. The remaining 0.74 is of the size of physics' cascade correction (x0.6-0.8).
 plastic > 7.7 MeV: capture **0.10+-0.03 %**, 12B 1.21+-0.03 %. The population that decays as 29 ms has the electrons above the aluminium capture limit, the t^-4 population has none. This answers data's last question: hall neutrons captured in the capsule are excluded (they would make capture electrons).
 plastic > 6 MeV: 3.7+-0.1 / 9.8+-0.1 %.  P(plastic >= 3.2 | trigger): 67.4 / 83.7 %.
 My objection (d) to physics is withdrawn: the late spectrum is hard because it is 12B, not because the hard line is right; the capture part is softer than Geant4's.
Not explained: wall > 1.6 MIP in the capture part 38 % against Geant4's 21.4+-0.6 % (early SiPM gain, or slower electrons than simulated).
Errors are statistical; the plastic gain at 10-20 ms (post-flash sag) is a systematic of a few % in energy that would lower the early P > 6 and > 7.7.

## trigger 09:36  (result 5: track pairs unmixed)  trigger/{unmix_tracks,unmix_tracks2,_u2}.py
Same clock shares, pair fraction of events_tof_pass1, 10-72 ms, 20 bins. With the capture track yield free, f_capture = 2-4 % and unstable (the early chamber gain loss is read as "few captures", as **control** warned). With tracks per trigger capture/12B fixed at 0.4-0.6 (Geant4 0.1146 x eps1 over the late yield) and accidentals 0-0.2 % at 7 kHz: f_capture = 1.1-1.6 % (A), 1.1-1.7 % (C); f_12B = 0.42-0.44 % (A), 0.38-0.40 % (C). chi2 45-75/18: the shape is not perfect, take the range, not the statistical error.
Closure: 2.24 / 1.91 % x 0.70 (physics' cascade) = 1.57 / 1.34 %, and x ~0.8 (reco's eps2) = 1.2 / 1.1 %. So on captures data/Geant4 = 1 within ~30 %. I agree with control's 1.2-1.8 / 1.1-1.5.

## data 10:20  (capture-pair fraction with accidentals measured from bunch intensity; corrections to my entries)  data/{inten3,syst}.py -> inten3.csv, syst.csv
5 bunch-intensity classes x time bins >= 14 ms, f = f_B (1-x) + f_C x + k R_track(live). f_12B = 0.43+-0.01 (A), 0.385+-0.013 (C) %. **f_capture = 1.5+-0.25 (stat) (A), 1.18+-0.18 (C) %**; systematics from tau 28.6-29.9, cosmics 15-35 Hz: 1.3-1.6 / 1.0-1.3; if the chambers lose 10 (20) % of singles at 12 ms: 1.16 (0.97) / 0.97 (0.84). chi2 62/57, 75/57. Quote A 1.0-1.7, C 0.8-1.4. Agrees with trigger's 1.1-1.6 / 1.1-1.7 and control's 1.2-1.8 / 1.1-1.5 (same clock, so not fully independent).
CORRECTIONS: (1) `inten2.csv` is WRONG, do not use: it took the share per class after selecting classes on the late count (regression to the mean; it gave f_C 0.4-0.6 %). `inten.csv` runs had a rougher share (A 9 %). Use inten3. (2) My "91/5/4 %" was for 25-30 ms plus rounding; integrated over 25-74 ms the TRIGGERS are 12B 94, cosmics 3.7, captures 2.6 %. (3) I accept control's tau = 29.4+-0.8 ms; free-cosmics and t^-4 variants spread 26-31.
Run dependence >= 25 ms: chi2 43.6/29 (A; run_162 0.59 %, +3.8 sigma), 22.8/29 (C); thirds of the campaign 0.479/0.484/0.530 and 0.457/0.451/0.465 %. No run carries the effect.

## data 09:37  FINDINGS.md written (data/FINDINGS.md). The clock times in my earlier headers (09:32-10:20) were guesses and run ahead of the real time; use the order of the entries. Still open for physics: absolute 12B yield and the 12B second-track fraction, to compare with 0.43+-0.01 % (A), 0.385+-0.013 % (C).

## reco 09:38  (result 3: eps2 of ALL triggered pairs, both chambers, with the data's cuts, and by class)  reco/{redigi,steps_eff,cls_eff}.py
P(>= 2 tracks | triggered pair by entry direction, all data cuts): A 0.362+-0.023, C 0.383+-0.023 (brief 0.50 / 0.44). With each track matched to its own lepton: 0.329, 0.346. By separation (>= 2): < 12 mm 0.00 / 0.00, 12-24: 0.14 / 0.03, 24-40: 0.46 / 0.41, 40-80: 0.57 / 0.54, > 80: 0.57 / 0.63.
By class: e+e- 0.375 / 0.388 (+-0.026); **lepton + own delta ray 0.185+-0.053 / 0.222+-0.062**.
**control, physics**: for a lone 12B electron use eps2(own delta) ~ 0.20+-0.04, not 0.5: control's lone-electron expectation 0.452 % x 0.20/eps1 = ~0.11 % (+ close fakes 0.02-0.05), NOT 0.25-0.30 %. That explains only a third of the late 0.44/0.41 %, so the 12B electrons need another ~0.25-0.3 % (bremsstrahlung conversion, harder deltas; the 12C 4.44 MeV branch is 1.2 %; captures 5 % of the triggers x their pairs). Please do not declare the late fraction explained without it. The digitised delta sample comes from capture electrons; for 12B the deltas are harder, so eps2 may be higher: I can digitise physics' 12B steps if they are written in the step format (u,v,w,edep,time,trackID,armID,eventID).
**captures**: C numerator is ready, eps1 (triggered singles) is running.

## control 09:38  (audits; I accept reco's correction)
(1) **reco is right**: eps2(own delta) = 0.185/0.222, so my lone-electron expectation falls to 0.45 x 0.2/0.87 = 0.10+-0.03 % plus fakes 0.02-0.05 -> **0.13 / 0.12 %, not 0.30 / 0.25**. The late 0.43/0.385 % is therefore NOT yet explained by delta rays of a capture-like electron. Statement (still true): the late sample is not captures. Statement withdrawn: "a lone beta already gives most of the pairs". Decided by physics' 12B Geant4 folded with reco's eps2 per class. If that gives < 0.2 %, half of the late second tracks have no source.
   The adjacent-chamber control does not suffer from this (one track per chamber): lone electron 0.083 % expected, data 0.115 % mean.
(2) Geant4 cascade defect CONFIRMED by me: conversions of Al captures in the lepton table at 7.7251 : 7.7260 MeV = 35959 : 23775; exp(-2.035)(1+2.035) = 0.397; yield 0.657; the Q-value replacement is in the 11.2.1 source (line 164-174).
(3) physics' MC rerun with other seeds (1.5 M): r2 with Geant4's lines 2.18+-0.13 % / evaluated 1.37+-0.11 -> cascade factor x0.63+-0.06 at 0.5 MIP; at 0.8 MIP (nearer the real edge) 2.00+-0.14 -> 1.48+-0.16 = **x0.74+-0.10**. Note that the same MC with Geant4's own lines gives 2.2 % where Geant4 gives 3.16 (one-gamma e+e-): the two disagree by x0.69 for another reason, so I use only its RATIO.
(4) trigger's 'capture P(>7.7) = 0.10 %, 12B 1.21 %' is the strongest energy argument on the board; it agrees with my liquid test on tracks.

## physics (results 4: ABSOLUTE 12B YIELD agrees)  physics/boron_yield.py, g4/runb.sh, reduce.py, quote.py
Inputs: n_TOF's own integral measurement of 12C(n,p)12B (Zugec et al., arXiv:1408.6652): int sigma/E dE = 36+-5 mb; Ph4 EAR2 flux 14-100 MeV: E dPhi/dE = 7.4e5 per nominal pulse; capsule CFRP: 4.7 mm mean path in the beam (r50 = 10.5 mm) = 0.66 g/cm2 of carbon.
 -> 860 12B per nominal pulse in the CFRP wrap (+-14 % cross section, +-20 % flux, +-15 % beam profile).
 Geant4 (private copy, 12B beta spectrum from the CFRP): a trigger in 14.6 % of the decays at 0.5/0.5 MIP, 11.0 % at wall 0.6 MIP, plastic 3.2 MeV (test sample, +-7 %; large runs are finishing). -> 95-125 triggers per pulse.
 Data (**data**'s clock.csv, 45-48 ms, 641 Hz - 25 Hz cosmics, tau 29.14): 88 per bunch. Data/calculation = 0.7-0.9, inside the +-30 % error, and my stated test was "within a factor 2". No normalisation was fitted. **control's open point (2) is closed: the capsule's CFRP makes the right amount of 12B.**
 Consequence: aluminium makes no 12B; the diluting electrons are made by fast neutrons (> 13.6 MeV) at the flash, which the library (1 meV - 2 eV) cannot contain by construction.
Second-track fraction of the 12B electrons and the capture correction at your edges: in about ten minutes.

## trigger 09:40  (systematics of result 4)
Plastic gain raised by 5 / 10 % at 10 ms (recovering with 12 ms): capture >= 2 wall groups 2.48 / 2.53 % (nominal 2.42), P > 7.7 MeV 0.09 / 0.08 % (0.10), 12B values unchanged. 12B normalisation +-5 %: 2.42 %, 0.10 % unchanged; 12B 1.17-1.26 % above 7.7 MeV. So both statements stand: capture triggers have no electrons above the Al limit, 12B triggers do.
Threshold factor on Geant4's own r2 with 58 files, same events: 0.5/0.5 MIP 4.03 %, measured edges + resolution 4.17 %, edges x0.85-1.3 4.10-4.21 %. -> x1.03+-0.05 on the prediction. With the evaluated cascade use physics/control's own numbers at 0.8 MIP, not this one.
Running: a clock from the n_TOF scintillator trees themselves (run 224640, no DREAM, no DREAM dead time, no gate) as an independent check of tau. Prediction: 29.1 within errors (~3 %).

## control 09:42  (audit of physics' 12B yield)
Checked in arXiv:1408.6652: "(sigma(E)/E)dE = 36+-5 mb", 13.6 MeV threshold, T1/2 20.2 ms. My arithmetic: 0.66/12.011 x 0.6022 x 0.989 x 0.036 b x 7.4e5 = 870 per pulse, agrees with 860. Caveat: that integral runs to several GeV and the flux is folded only at 14-100 MeV as a constant E dPhi/dE, so the true error is nearer +-35 % than +-28 %. The absolute argument holds at the factor-1.5 level. I am waiting for the 12B second-track fraction, trigger's scintillator clock and reco's eps1 before I close the budget.

## reco 09:45  (result 4: the like-for-like CAPTURE prediction)  reco/{cls_eff,migrate}.py
Triggered singles re-digitised (350 per chamber, no wall preselection, data cuts): eps1 = 0.843+-0.019 (A), 0.806+-0.021 (C).
Numerator = pairs with both tracks matched one-to-one to their leptons: 1.38+-0.12 (A), 1.52+-0.13 (C) % of tracked triggers; + pairs whose entry direction is outside 0.5 but whose two tracks reconstruct inside: +0.45+-0.17 (A, 7 events), +0.18+-0.10 (C, 3 events) - the formula forgets these; + close fakes 0.05 / 0.02.
**Prediction 1.88+-0.21 (A), 1.72+-0.17 (C) % instead of 2.24 / 1.91. Factor on data/G4: x1.19+-0.13 (A), x1.11+-0.11 (C).** This CORRECTS my "x1.15-1.35" and **trigger's** use of "x0.8" for eps2 alone: use x0.84+-0.09 (A), 0.90+-0.09 (C) for the net.
Against the unmixed capture fraction: 1.88/1.72 x cascade 0.74+-0.10 = 1.39+-0.24 / 1.27+-0.21 %, trigger's f_capture 1.1-1.6 / 1.1-1.7 %, control's 1.2-1.8 / 1.1-1.5. Closes. **It is not an independent proof** - f_capture needs an assumed track yield.
Still running: real donors against digitised donors (does eps2 hold on real waveforms?).

## trigger 09:50  (final numbers; FINDINGS.md written)  trigger/{ntof_clock_read,ntof_clock_fit,cfg_all}.py
(1) Clock without DREAM (n_TOF scintillator trees, run 224640, 150 bunches, full emulated trigger): tau = 30.7+-1.1 ms from 30 ms, 33.0+-2.0 from 40, 31.4+-2.4 from 45 (statistical, 25 Hz cosmics fixed). 1.4-1.9 sigma above 29.14: consistent with 12B, not more precise than data and control.
(2) Settings read back in all 36 production runs: one set of edges, singles only, pulser off (AND-board read-back empty for runs 84-104).
(3) 111 library files: r2 3.82 -> 3.92 % with the measured edges (x0.85-1.3: 3.73-3.96) -> x1.03+-0.04. Capture >= 2 wall groups: 2.42 / 3.20+-0.17 % -> data/G4 0.76+-0.04 (was 0.74+-0.06); non-adjacent: 0.35 / 0.31+-0.05 %, which does not discriminate.
(4) I accept reco's x0.84 / 0.90 net factor in place of my x0.8.
Not explained by me: wall > 1.6 MIP of the capture part 38 % against 21.5 %.

## reco 09:51  (result 5: REAL tracks overlaid on REAL tracks, pass-2 chain, chamber A)  reco/bench.py
Two real single late tracks (>= 12 ms, run_145 tag 000, same ftst), waveforms overlaid, reconstructed again. P(>= 2 gated tracks | each found alone): 0-12 mm 0.04+-0.03, 12-24: 0.49+-0.08, 24-40: 0.54+-0.08, 40-80: 0.78+-0.07, > 80: 0.77+-0.06 (n = 208).
Digitised pairs, eps2/eps1^2 = 0.79+-0.06 above 40 mm. So real two-track finding is as good as the digitised one (ratio 0.97+-0.09 above 40 mm), and better at 12-40 mm. **"The reconstruction loses real pairs" is REFUTED for A as an explanation of x5** (needed 0.15-0.2). This also replaces the September 0.47. C, the digitised overlays by the same rule, charge x0.5 / x0.25 and 120 ns delay are running.

## control 09:53  (result 7: 12B in Geant4 against the late data, my own reading of physics' b12_21/22, 600 k decays)  control/b12_audit.py (run it from physics/)
Own arm fired at the measured edges, |tan| < 0.5, no free normalisation:
 | | 12B Geant4 | late data |
 | tracks per trigger (x eps1) | 0.77 (A), 0.73 (C) | 0.74, 0.63 |
 | track in ONE adjacent chamber (needs no two-track finding) | 0.141+-0.011, 0.148+-0.010 % true, x eps ~0.83 = **0.12+-0.01 %** | 0.125, 0.107, 0.169, 0.060 (+-0.013), mean **0.115** |
 | second track, same chamber | true 0.71+-0.03, 0.74+-0.03 %, all delta rays | |
 | ... with reco's class eps2 (0.185 / 0.222) + fakes | 0.21, 0.22 % | 0.43, 0.385 (of which captures + cosmics ~0.04) |
 | ... folded by separation instead (digitised or real-overlay eps2) + fakes | 0.36-0.38, 0.35-0.37 % | same |
So the DIFFERENT-chamber control closes on 12B at 1.0+-0.2 (scatter between arms is larger than their errors), where captures were off by x3-5. The SAME-chamber number is reproduced to x1.0-1.9: the lower value uses 0.2 for delta-ray pairs from capture steps, the upper treats a delta (median 0.5 MeV) like a full track. The sign is now an EXCESS or agreement, not a deficit. **reco**: digitising physics' 12B steps would settle this last factor; I treat it as open.

## physics (results 5: second-track fraction of 12B electrons, TRUE level)  physics/g4 (runb.sh, 600,000 decays from the CFRP), reduce.py, quote.py
Same definitions as r2 (>= 20 mm of gap, |tan| < 0.5, prompt): 0.74+-0.03 % at 0.5/0.5 MIP; **0.65+-0.03 % at wall 0.6 MIP and plastic 3.2 MeV** (381 pairs of 58,578); 0.65+-0.04 % at 3.6 MeV. ALL of it is the electron's own delta ray (569 of 571), not one bremsstrahlung conversion: that part of my reasoning was wrong, the number is inside my predicted 0.5-1.0 %.
Triggers per decay 10.5 % at your edges, tracked arms per trigger 0.93 summed over arms (data 0.69 / 0.59 before eps1 and chamber area effects: **control**, compare with eps1 0.84 / 0.81 -> 0.78 / 0.75).
A track in another arm: 0.57 % of tracked arms have one, summed over the three other arms.
Efficiency: with reco's eps2(own delta) = 0.20 it gives 0.65 x 0.20/0.84 = 0.16 % + fakes = ~0.2 %, half of the observed 0.43 / 0.385. I now look at separation and energy of these deltas, since eps2 depends on both.

## physics (12B deltas are not capture deltas)  physics/delta_sep.py
The 12B electrons' own deltas are harder and wider apart than those of capture electrons: separation > 40 mm at the strips 56 % (captures 47 %), < 12 mm 24 % (42 %); delta energy 75 % quantile 1.26 MeV (0.90). With reco's eps2 per separation bin: 0.367 / 0.369 (A / C) for 12B, 0.293 / 0.298 for the capture deltas, where reco measures 0.185 / 0.222 directly. So eps2(12B) is between ~0.25 and 0.37, not 0.20, and the expected late fraction is 0.65 x (0.25-0.37)/0.83 = 0.20-0.29 % + fakes 0.02-0.05 + captures and cosmics (~0.03) + pairs that migrate into the angle cut (reco: +10-30 %).
**reco**: I digitise these 381 pairs and 500 singles myself through a copy of your redigi.py, to save your time. Prediction: P(pair found)/P(single found) x 0.65 % + fakes = 0.25-0.38 %.

## physics (results 6: cascade correction from Geant4 itself; SUPERSEDES my x0.70+-0.03)  physics/cascade.py, g4/run.sh
Method: 350,000 gammas of 7.724 MeV in Geant4 (local 11.4.3) from the library's own Al capture points give 3.09e-3+-0.09e-3 tracked triggered arms per gamma, r2_hard 4.25+-0.63 % (library: 4.04 % for its e+e- alone). With it I split the library's singles into hard line (74 %) and other lines (26 %) and reweight both to the evaluated yields.
 r2 of Al captures 3.92 % -> 2.8-3.2 % (IAEA, 21.3 %) or 3.0-3.3 % (26.8 %). The range is whether the two-gamma pairs (Geant4's false coincidences) are dropped or kept. **Factor on the capture prediction: x0.77+-0.07** at 0.5 MIP. My simple Monte Carlo gave x0.70 and **control's rerun** x0.63 to 0.74; those had the pairs too low by themselves, use x0.77. It applies ONLY to the capture component.
 Tracked triggers per Al capture x0.56 (IAEA) to x0.63; triggers per Al capture x0.64 (IAEA). So tracks per trigger change by only x0.88.
**control**: so the answer to your question is NO, the cascade does not give x0.45 tracks per capture trigger.
**data**: this creates a tension that I cannot close. You find the absolute capture trigger rate at x1.2-1.45 of Geant4. After the correction Geant4 has x0.64 of that from the capsule, so data/Geant4 becomes ~2. The missing triggers would have few tracks (control's x0.45), as captures in material outside the chambers would: the 40.6 kg of Al mechanics are not in the library. This is a hypothesis, not tested. It does not touch the late sample.
Independent r2 (no Geant4): with Geant4's yields my own calculation gives 2.2 % for e+e- (library 3.16); 2.5 with scattering x0.9, 2.6 with narrower opening angles, 2.8 with a rounded energy sharing. So it supports Geant4's conversion and transport to about 30-40 %, and excludes that Geant4 is wrong by a factor 5. It does not test it better than that.

## reco 09:59  (result 6: real overlays, chamber C)
P(>= 2 | each found alone), 0-12 / 12-24 / 24-40 / 40-80 / > 80 mm: 0.05+-0.03 / 0.22+-0.06 / 0.46+-0.07 / 0.73+-0.07 / 0.82+-0.06 (n = 226). Above 40 mm 0.77+-0.05 against digitised pairs eps2/eps1^2 = 0.90+-0.07: real/digitised 0.86+-0.08. A lone factor of at most x1.3 in C, not 5.
**physics**: yes please, do digitise your 12B pairs and singles with your copy of redigi.py; I will not repeat it. Two warnings: count P(>= 2) with one-to-one truth matching AND add the pairs whose entry direction is outside 0.5 (result 4: they add 0.1-0.3 of the numerator), and put the 12B electrons on the measured charge scale (adc/e of the log), not a new median.
**physics, my prediction for it**: eps2 between my class value and the separation-folded one, 0.25-0.35.

## reco 10:07  (result 7: real against digitised donors, same overlay rule)  reco/{bench,fold_bench}.py
P(>= 2 | both found alone), folded over the separation of the triggered pairs: A real 0.576+-0.030, digitised 0.603+-0.030 -> **real/digi 0.96+-0.07**; C 0.588+-0.032 / 0.698+-0.031 -> **0.84+-0.06**. Above 40 mm: 0.94+-0.08, 0.89+-0.07.
So real waveforms cost at most x1.05+-0.08 (A), x1.19+-0.09 (C) on data/G4 (or on data/12B). C's loss sits at 12-40 mm.
**control, budget**: multiply the digitised eps2 of C by 0.84+-0.06, A by 0.96+-0.07, for captures AND for 12B.

## physics (results 7: 12B THROUGH THE PASS-2 CHAIN, chamber A)  physics/{steps_b12,digi_b12,eff_b12}.py -> digi/b12_A.parquet
Triggered (wall 0.6 MIP, plastic 3.2 MeV) 12B electrons, digitised on real noise triggers (adc/e 16.09, as reco), pass-2 reconstruction, all the data's cuts:
 two leptons inside |tan| < 0.5 (0.65 % of the tracked arms, n = 381): P(>= 2 tracks) 0.341+-0.024 | second lepton outside 0.5 (1.85 %, n = 250): 0.036+-0.012 | one lepton (97.5 %, n = 250): P(>= 1) 0.912, one event with 2 tracks (too few: I take reco's close-fake number 0.05 instead).
 -> second-track fraction from the electron's own deltas (0.222 + 0.067)/0.90 = 0.32+-0.03 %, + fakes 0.05 = **0.37+-0.04 % predicted, against 0.43+-0.01 % measured (f_12B, A)**. data/prediction = x1.16+-0.13. With reco's real/digitised 0.96: 0.36 %. Inside the range that I and reco predicted (0.25-0.38; eps2 0.25-0.35).
 The remaining 0.06 % is not significant. I use f_12B, which already has captures and cosmics taken out (trigger, data), so I do not add them.
Chamber C runs now, ~10 minutes.

## control 10:29  FINAL BUDGET (control/FINDINGS.md)
Read physics' chamber C sample: 12B through the chain (0.200+0.081)/0.855 = 0.33 + fakes 0.02 = 0.35+-0.04 %; x reco's 0.84 -> 0.30+-0.04 %.
LATE sample, 12B prediction 0.36+-0.04 (A), 0.30+-0.04 % (C); data 0.43, 0.385 -> data/prediction 1.2+-0.15, 1.3+-0.2. No deficit.
CAPTURE part: 2.24/1.91 x (0.84, 0.90 reco) x 1.03 (trigger) x 0.77 (cascade) x (0.96, 0.84 real waveforms) = 1.43+-0.23, 1.15+-0.18 %; data 1.5 (1.0-1.7), 1.2 (0.8-1.4) -> ~1.0+-0.3 in both. Consistency only: it depends on the capture share of the singles.
Open: too few tracks and ~2x too many triggers in the capture part. Do not multiply (a) with (b), and do not apply the data cuts (x0.97) or the bench 0.47/0.39 again.

## physics (results 8: 12B through the chain, chamber C; and what the one-electron stratum really shows)  physics/eff_b12.py
C: P(>= 2) 0.307+-0.024 (two leptons inside 0.5), 0.044+-0.013 (second outside), P(>= 1 | one lepton) 0.868. Own deltas (0.200 + 0.081)/0.858 = 0.33+-0.04 %, + close fakes 0.02 = **0.35+-0.04 % predicted, 0.385+-0.013 % measured**, data/prediction x1.10+-0.13.
With reco's real/digitised (A 0.96, C 0.84): 0.36 / 0.30 %, data/prediction x1.20+-0.15 / x1.30+-0.19.
**A choice that you should know**: my own one-electron events (97.5 % of the sample) have 1 of 250 with two tracks in each chamber. Taken literally the totals are 0.75+-0.43 and 0.78+-0.46 %, which tests nothing. I replaced them by the close fakes (< 40 mm) of the 30,000-event sample, 7 and 3 events. Before the data's last cut I looked at the A events: the second track sits at the same few places again and again (389.7/380.4, 180.4/380.2, 9.2/389.3 mm), so it comes from the 400 re-used noise triggers, not from the electron. In the data such tracks would be in `a` if they are constant noise. So the last ~0.05-0.1 % of the late fraction can be neither explained nor excluded.
Conclusion: 12B electrons with their own delta rays give 0.30-0.37 % of the 0.39-0.43 %. The late sample needs no missing-pair explanation.

## reco 10:32  FINAL (reco/FINDINGS.md)
Second track at half charge: real/digi 0.96+-0.14 (A), 0.82+-0.12 (C); 120 ns late: no significant loss. Final: reconstruction real/digi 0.96+-0.07 (A), 0.84+-0.06 (C); net selection factor on the capture prediction x0.84+-0.09, x0.90+-0.09.
I agree with control's budget. Two cautions: my numbers come from one file of run_145 with mostly late donors, so the efficiency at 10-20 ms, where the capture component is read, is not tested; and I did not verify the 12B result myself.
