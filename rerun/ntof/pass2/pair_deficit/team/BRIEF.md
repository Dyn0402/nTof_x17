# Team brief: why does the data have ~5 times fewer same-chamber pairs than Geant4?

Repo: /home/dylan/PycharmProjects/nTof_x17 (read its CLAUDE.md; no new data taking, no hardware checks, ever). Python: .venv/bin/python (`-m sept26_prelim_analysis.<module>` from the repo root).
Environment for pass 2: `export WORK_DATA=/media/ucla/work X17_W_STRIP=35.1 X17_G4_W_MESH=35.1`.

## Observation
Of the triggered events with a track in a chamber, the fraction with a second, correlated track in the SAME chamber:
| chamber | Geant4 predicted | data | data/Geant4 |
| A | 2.24 +- 0.15 % | 0.44 % | 0.20 +- 0.02 |
| C | 1.91 +- 0.15 % | 0.41 % | 0.21 +- 0.02 |
The prediction = [ r2 * eps2 + (1 - r2) * f12 ] / eps1.  r2 (~3.7-3.9 %) = Geant4 triggered events with a track-like lepton (>= 20 mm of gap) that have two; eps2 (~0.50 A, 0.44 C, folded over true separation) =
P(both found | 2 leptons) from Geant4 steps digitised onto real noise triggers and reconstructed by pass 2; eps1 (0.89, 0.85) the same for one; f12 the close fake pairs.  The data number is the intercept `a` of a fit
of (events with >= 2 tracks)/(events with >= 1) against rate, >= 25 ms after the flash (the slope is accidentals).
About 80 % of the predicted pairs are e+e- from one converting capture gamma; the capsule's aluminium makes most triggers (78 k of 105 k), captures elsewhere 26.5 k.
These are one session's numbers, not established facts. Check anything you lean on, including the formula. "The comparison is not like for like" is a possible answer, and so is a combination of factors.

## Already seen (not explanations)
- The ratio survives the new library, an equal angle cut (0.5 both sides) and separation-folded eps2.
- Data tracks per trigger / Geant4 singles per trigger = 1.11 (A), 1.01 (C), against eps1 = 0.89, 0.85.
- "Correlated pairs" have no vertex excess at the capsule; opening-angle shape agrees with g4_all in A (chi2 9.5/6), poorly in C (40.6/6).
- Dividing by the overlay-bench two-track recovery (0.47 / 0.39) instead gives data/G4 0.46-0.81 depending on the efficiency; that route starts from a different pair count (acc-weighted, ~1.8 % per single). The two routes disagree. Why?

## Where things are
- Code: sept26_prelim_analysis/same_chamber_{g4,compare,physics,scatter}.py; rerun/ntof/pass2/pair_excess/ (pair_fold.py = this prediction; report.html); ntof_cosmics/g4_digi/{run_digi,pair_response,closure}.py, run_pass2.sh.
  History: sept26_prelim_analysis/SAME_CHAMBER_PAIRS.md, TWO_TRACK_LIMIT_RESUME.md; rerun/ntof/pass2/{AUDIT_PLAN_2026-12-16.md,DOWNSTREAM.sh,before_after.html}; rerun/ntof/PASS1_DOWNSTREAM.sh; docs/PARAMETERS.md.
- Data tracks: `pass1_tracks.read(cols, arms=...)` in sept26_prelim_analysis (reads /media/ucla/work/ntof_pass2/, columns `gated`, tanx, tany, x_t0, y_t0, t_since_flash_ns...). Stage 2 and 3: /media/ucla/work/ntof_pass2/{stage2,stage3,stage3_vt}. Analysis outputs: ana/.
- Geant4 pair truth (one row per lepton in a gap; trig_arms bitmask, arm 0=D 1=B 2=A 3=C): /media/ucla/work/ntof_pass2/g4_sim/same_arm/{parts,out}. Its trigger: ANY arm with a SiPM bar >= 0.5 MIP and a plastic >= 0.5 MIP, no time window.
  Code that made it: lxplus ~/condor/ntof/G4LIB1223/samearm/{same_arm_pairs,thermal_accounting}.py.
- Digitised Geant4, 30,000 events per chamber: /media/ucla/work/ntof_pass2/g4_sim/g4_{A,C}_ear2_he055e49_pass2.parquet, and pair_response/*_ear2_he055e49_pass2_{response.json,pairs.parquet}.
  Steps: /media/dylan/data/x17/ntof_cosmics/g4_digi/steps_ear2_he055e49 (NOTE: `file` column is always in.root; use run_digi._read_steps).
- Full ROOT library (731 GB): EOS /eos/experiment/ntof/data/x17/full_sim/neutrons_thermal_ear2_he055e49. Simulation code: ~/CLionProjects/MX17_Geant, MX17_Full_Geant.
- Scintillator data and calibration: ntof_scint_stack/README.md, trigger documentation in the repo and in ntof_*/; DAQ trigger logic must be established from sources, not assumed.
- Real waveforms (decoded_root) of n_TOF runs: EOS /eos/experiment/ntof/data/x17/july_beam/runs (few are local). EOS from the desktop: ~/.venvs/xrd/bin/python with XRootD on root://eospublic.cern.ch. lxplus: `ssh -o BatchMode=yes lxplus` only.

## Roles
- trigger : is the trigger in Geant4 the trigger of the data? Actual logic, thresholds, coincidence window, which arm fired, per-arm or global, what fraction of data triggers have scintillator hits like Geant4's. Does r2 depend on it?
- reco    : does the real reconstruction find two tracks as often as the digitised one? Real pile-up/overlay of real tracks, noise, seeding, slimming, x-y pairing, gating, t0 cuts; is `found` in pair_response the same selection as `events()` in the data?
            Reconcile with the bench two-track recovery (0.47/0.39).
- physics : is Geant4's pair rate right? Origin and place of the pairs, gamma energies, capture cascade, conversions near the chamber, delta rays, the >= 20 mm track definition, secondaries; an independent estimate of r2 (analytic or NIST/XCOM based).
- data    : is the data number right? Selection flow from stage 2 to `a`, second tracks lost or merged per cut, the rate fit, time ranges, run dependence, and what the single-track DENOMINATOR contains (backgrounds that Geant4 lacks).
- control : comparisons that share some factors and not others: pairs in DIFFERENT chambers (needs no two-track separation), pairs vs separation, single rates per trigger, energy in the walls. Also the sceptic: audit the other four and the prediction formula.

## Working rules
- Write only in your own folder /media/ucla/work/ntof_pass2/pair5/team/<role>/. Do not edit the repo, commit, delete anything, or change shared inputs. Import the repo code; copy a script to change it.
- At most 3 processes and 6 GB of memory each (five of you share the machine). No condor jobs: if one is needed, write down what and why for the lead. Work off lxplus only for light reads.
- Write scripts that finish in about a minute where possible; split long ones.
- No sending mail, no publishing.
- State the prediction of a hypothesis BEFORE looking at the test. Give errors, and say when a test cannot discriminate. Quote factors on data/Geant4 (e.g. "x1.4 +- 0.1") so that they can be multiplied; do not count one twice.

## Working together
Board: /media/ucla/work/ntof_pass2/pair5/team/BOARD.md. Append only, with `cat >> BOARD.md`, each entry headed `## <role> <HH:MM>`. Post (1) your hypotheses and predictions early, (2) each result as it comes, with numbers and the
script path, (3) challenges to others' entries and answers to challenges addressed to you. Read the board before each new test and again before finishing. If your data can test someone else's hypothesis, do it and post it.
Finish with FINDINGS.md in your folder: what is established, what is refuted, what cannot be decided, confidence, and what evidence would change your mind.
