# trigger: is the simulated trigger the trigger of the data, and does it explain the factor of five?

**Answer.** The trigger LOGIC is the same, and its differences change the predicted pair fraction by x1.03 +- 0.04. What differs is the SOURCE of the
triggers. At 25 ms and later about 90 % of the data triggers are not captures: they are electrons above the aluminium capture limit that decay with
12B's lifetime (hypothesis and clock: `data`; absolute yield: `physics`). For the capture part, the trigger-only pair observable is at 0.76 +- 0.04 of Geant4.

## The real trigger (documented: `n1081b_config.json` of all 36 production runs, `cfg_all.py`; `nTof_x17_DAQ/n1081b/RUN_MODES_2026-07.md`)
- Per arm: analogue top+bottom sum of one of 4 wall groups AND one of 2 plastic bars, 20 ns logic gates. OR over the four arms. No prescale.
- Edges, the same in every run: wall 25/35/34/36 mV, plastic 118/139/157/134 mV (A/B/C/D). The effective edges in the data are 26/35/38/37 and 112/136/151/130 mV.
- The trigger builder has only the "singles" input on; the pulser input is off. The final OR adds the flash line. A gate accepts ~1-76 ms after the flash.
- In MeV (cosmic-muon calibration, 4-7 %): plastic A 2.88/2.59, C 2.11/2.20, D 2.84/2.23 = 0.63-0.86 MIP. The nominal label is 0.90 MIP; Geant4 uses 0.5. Wall ~0.6 MIP on a group; Geant4 0.5 on a bar.
- Assumed: B's energy scale (no muon calibration; D's used). In runs 84-104 the read-back of the wall-AND-plastic board is empty; the setting there is taken from the other runs.

## Factors
| item | effect | status |
|---|---|---|
| plastic edge, wall group, resolution (Geant4 r2 3.82 -> 3.92 %, edges x0.85-1.3 give 3.73-3.96 %, 111 of 500 files, all particles, per bar) | prediction x1.03 +- 0.04 | established for the library as it is; with a corrected gamma cascade use physics/control |
| 20 ns window | x1.00 | established |
| other-arm triggers (r2 1.30 +- 0.34 % against 3.81 +- 0.09 % own arm; 2.5 % of tracked triggers in Geant4, ~2 % in data) | x1.00 | established |
| random wall x plastic coincidences: 0.01 Hz per arm against ~140 Hz | x1.00 | refuted as a cause |
| cosmics: 25 Hz, 2-9 % of triggers at 25-75 ms, ~4 % on average | < x1.1 | established |
| non-capture source, >= 25 ms | the dominant term; it replaces the prediction, it is not an efficiency | see below |
Do not multiply the last row with a cascade factor on the late sample: the cascade applies only to captures.

## Tests with triggers only (no track asked)
1. All late triggers, equal MeV edges: >= 2 wall groups 1.47 +- 0.01 % in data, 3.20 +- 0.17 % in Geant4. So pairs are already missing in the triggers, before the Micromegas.
2. Unmixed with data's clock (`unmix.py`, 10-72 ms), capture part / 29 ms part:
   >= 2 wall groups 2.42 +- 0.05 / 1.34 +- 0.03 % (capture data/Geant4 0.76 +- 0.04); plastic > 7.7 MeV 0.10 +- 0.03 / 1.21 +- 0.03 %; plastic > 6 MeV 3.7 / 9.8 %.
   A 5-10 % gain sag at 10 ms and +-5 % on the 12B normalisation do not change this.
3. Track pairs with the same shares (`_u2.py`): f_capture 1.1-1.6 % (A), 1.1-1.7 % (C); late source 0.42-0.44 / 0.38-0.40 %. This needs an assumed track yield (0.4-0.6 of the late one). Left free, it gives 2-4 %. chi2 is 42-79 for 18.
4. Independent clock from the n_TOF scintillator trees (`ntof_clock_read.py`, `ntof_clock_fit.py`; run 224640, 150 bunches, no DREAM, no dead time, no gate):
   tau = 30.7 +- 1.1 ms from 30 ms, 30.7 +- 1.3 from 35, 33.0 +- 2.0 from 40, 31.4 +- 2.4 from 45 (25 Hz cosmics fixed; +-10 Hz moves it by 0.6). This is 1.4 sigma (1.9 for the 40 ms start) above
   12B's 29.14 ms. It is consistent with 12B but does not add precision to `data` (29.0 +- 0.6) and `control` (29.4 +- 0.8). A free cosmic rate is not constrained by this sample.

## Refuted
- My own first view that the data triggers are captures with a trigger mismatch. Random triggers. An early claim (control, withdrawn) of x1.6 from the plastic edge: it tested each lepton alone, not the bar sum.
- 28Al betas (<= 2.9 MeV) as triggers; hall neutrons captured in the capsule as the late source (no capture electron exceeds 7.7 MeV).

## Undecided
- Whether the 0.76 is entirely Geant4's wrong aluminium cascade (physics: x0.6-0.75 on r2). It has the right size; I did not test it separately.
- The capture part has more wall signals > 1.6 MIP than Geant4 (38 % against 21.5 +- 0.5 %). Not explained (early SiPM gain or slower electrons).
- f_capture from tracks to better than ~30 %: early chamber efficiency and accidentals are not separated.
- Whether 12B electrons make the observed late second-track fraction: physics/reco.

## Confidence, and what would change my mind
Trigger logic and edges: high. No random component: high. Late source not capture: high (energy, time, single-arm topology agree). It would change if the plastic scale were wrong by > 30 % above 6 MeV only late, or if a simulation of 12B in the CFRP failed the late plastic spectrum.

## Scripts (this folder)
cfg_all.py (settings), reduce_scint.py + xio.py (library scintillator sums, 1 file per 30 s), g4_var.py (variants), g4_parts_variants.py (own/other arm), data_own.py, data_vs_eplas.py,
data_all_trig.py, data_all_trig_t5.py, compare_all.py, wall2.py, rand_coinc.py, vs_time.py, unmix.py, unmix_tracks.py, unmix_tracks2.py -> _u2.py, rate_time.py, ntof_clock_read.py.
