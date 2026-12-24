# reco: does the reconstruction find two tracks in data as often as in the digitised Geant4?

**Answer.** Yes, within 5 % in chamber A and 16 % in chamber C. The reconstruction does not explain the factor 5. The selection behind the
prediction and the selection behind the data are not identical, and the differences are worth x1.19 +- 0.13 (A) and x1.11 +- 0.11 (C).

All factors multiply data/Geant4. The first group applies to the CAPTURE prediction only. The rest of the deficit is the source of the late singles (12B electrons), found by data, control, trigger and physics.

## 1. Selection, step by step (triggered Geant4 events re-digitised without the wall preselection: 423 / 431 pairs, 350 singles per chamber)
Cumulative probabilities. "Two" = P(>= 2 tracks | two leptons that enter with |tan| < 0.5). "One" = P(>= 1 track | one such lepton). Errors about 0.024 (two), 0.02 (one).

| step | in the prediction? | two, A | two, C | one, A | one, C |
|---|---|---|---|---|---|
| reco gate (x-y coincidence, both views plausible) | yes | 0.442 | 0.427 | 0.903 | 0.831 |
| abs(tan) < 0.5 | yes | 0.397 | 0.392 | 0.866 | 0.809 |
| t0 <= 300 ns, both views | no | 0.397 | 0.392 | 0.866 | 0.809 |
| censored window | no | 0.371 | 0.383 | 0.851 | 0.806 |
| low charge (r28) | no | 0.362 | 0.383 | 0.843 | 0.806 |
| used by the brief | | 0.50 | 0.44 | 0.89 | 0.85 |

- The cuts missing from pair_response cost little. In A they mostly remove fakes of the re-used overlay triggers. On the data they cost x0.97 (A), x1.00 (C) (data agent).
- With one-to-one matching of tracks to leptons, "two" is 0.329 (A), 0.346 (C).
- eps2 was too high for two reasons. The digitised sample keeps events whose leading track reaches the wall (0.86 of the triggered singles, 0.61 of the pairs). And r2 cuts on the entry direction, eps2 on the fitted line.
- The formula also forgets pairs that enter outside 0.5 and are reconstructed inside. They add 0.45 +- 0.17 (A, 7 events) and 0.18 +- 0.10 % (C, 3 events).
- Like-for-like capture prediction: **1.88 +- 0.21 % (A), 1.72 +- 0.17 % (C)**, instead of 2.24 / 1.91.
- Not run on the digitised events: the v(t) correction and the angle map (the simulated chamber is ideal, so there is nothing to correct), the ringing correction (quiet overlays).
- By class, eps2 (A / C): e+e- 0.375 / 0.388 +- 0.026; lepton + own delta ray 0.185 +- 0.053 / 0.222 +- 0.062 (capture electrons).

## 2. Real tracks overlaid on real tracks
Two single gated tracks (>= 12 ms, run_145 stat090_0000, first file, same clock phase); waveforms overlaid, pass-2 chain. P(>= 2 tracks | each found alone). The same overlay rule on digitised singles is the reference.

| separation [mm] | A real | A digi | C real | C digi |
|---|---|---|---|---|
| 0-12 | 0.04 | 0.00 | 0.05 | 0.07 |
| 12-24 | 0.49 | 0.31 | 0.22 | 0.41 |
| 24-40 | 0.54 | 0.69 | 0.46 | 0.71 |
| 40-80 | 0.78 | 0.77 | 0.73 | 0.85 |
| > 80 | 0.77 | 0.87 | 0.82 | 0.89 |
| folded over the triggered pairs | 0.576 +- 0.030 | 0.603 +- 0.030 | 0.588 +- 0.032 | 0.698 +- 0.031 |
| **real / digitised** | **0.96 +- 0.07** | | **0.84 +- 0.06** | |

(Errors per bin 0.03-0.09. The folded values use (k + 1/2)/(n + 1) per bin.)

- Charge of the second track x0.5: folded 0.45 +- 0.05 (A), 0.44 +- 0.05 (C). Digitised, same scaling: 0.47, 0.54; ratios 0.96 +- 0.14, 0.82 +- 0.12.
- Charge x0.25: 0.22 +- 0.04, 0.21 +- 0.04 (real only). A faint second track is lost.
- Second track 120 ns late: 0.55 +- 0.04, 0.54 +- 0.04 (real only). No significant loss.

## 3. The bench recovery 0.47 / 0.39
- It must not multiply the acceptance-weighted pair ratio (0.0182 / 0.0219). That ratio already contains the separation loss (`_sep_eff`, mean 0.51 / 0.62). The two-track loss was counted twice, and the values 0.46-0.81 are an artefact. Without it the second route gives 1.62 (A), 1.86 (C) %.
- It is also the September chain. With pass 2, >= 24 mm apart in both views, both tracks come back correctly in 0.84 +- 0.05 (A), 0.78 +- 0.05 (C). The donor selection differs, so this is not a pure before/after.

## Status
**Established**: real two-track finding is within x1.05 +- 0.08 (A) and x1.19 +- 0.09 (C) of the digitised one; the double count.
**Refuted**: that the reconstruction, its gate or the later cuts hide a factor 5. That would need a real/digitised ratio of 0.2.
**Undecidable here**
- Whether C's 0.84 is a real mismatch or a fluctuation (2.7 sigma, one file).
- Efficiency at 10-20 ms, where captures matter: the donors are mostly late, and the overlay triggers are quiet.
- The migration term, from 7 and 3 events.
- Pairs closer than 12 mm: neither chain finds them, so their number rests on Geant4 alone.
**Confidence**: high that the reconstruction is not the cause; moderate (10 %) on the net capture factor.
**Would change my mind**: the overlay on another run or on 10-20 ms donors giving real/digitised below 0.5.

**Limits of the method.** One file of one sub-run. Hits are emulated from the waveforms: 12-14 % of the A donors and 6-12 % of the C donors do not come back as exactly one track, and those are left out. Real donors use the data bundle, digitised ones the ideal-chamber bundle. The comparison is conditional on each track being found alone, so it does not test eps1.

## Scripts (this folder; outputs in out/)
redigi.py, steps_eff.py, cls_eff.py (section 1); direct.py, migrate.py (selection weights, migration); bench.py, fold_bench.py (section 2); routes.py (section 3).
bench.py was not run for digitised donors at x0.25 or with a delay.
