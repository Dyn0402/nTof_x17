# Scintillators of arm B, mapped like those of A, C and D (2026-12-30)

**Answer: yes, for all three layers.** In the beam, chamber B's recovered angle points at its wall and plastic as well as the other chambers do.
For muons, the liquid of B fires on 67 % (438 of 656), more than A (54 %), D (33 %) and C (11 %) in the same selection. B is the best of the four cells.
The muon map of B is about 40 mm wide in u and 50 mm in v. It is reliable in its overall shape, and least certain in the two outer columns.

## Why the old muon sample of B was empty

`liquid_salvage` needs the minimum-ionising peak of each plastic bar, and `mip_per_bar.csv` has none for B (bar 1 had 34 usable muons and the fit asks for 40, bar 2 has
no row). The comparison with a missing number is false for every muon, so n = 0. The tracks were there (492, all matched to the n_TOF clock). With a reference, 18 to 36 of them
pass. The rest were lost because that pass used the full drift velocity: B's cathode stood at about 120 V in run_149, the velocity is 4.9 µm/ns, and the angles came out about 8 times
too small.

## Samples

| | A | B | C | D |
|---|---|---|---|---|
| beam: gated tracks used (`beam_maps`, r5) | | 361,077, of which 315,026 after 10 ms | | |
| run_149 on the n_TOF clock: one good fit in the chamber, slopes below 1.2 | 4285 | 1149 | 3706 | 5904 (many are noise) |
| of these, muons that pass the C4 tag | 2103 | 656 | 1706 | 488 |
| lines from the opposite chamber that pass the tag | 106 | 47 | 142 | none (needs B's angle) |

The recovery of B in the r4 and r5 tables covers beam pulses only. Beam runs 126, 128, 135 and 141 have no usable B track. Here run_149 gets its own velocity, from muons that crossed B and D.

## Method

1. `beam_maps.py` gives B's rows (`b_tanx`, `b_tany`) to the unchanged code of `ntof_scint_stack` (`extract`, `ana`). Compare with `ntof_pass2/ana_r5/scint_stack`.
2. `cosmic_hits.py` reads all four arms of the n_TOF files for each of the 47,676 matched triggers of run_149.
3. `muons.py` uses the pass-2 (r5) tracks and the C4 tag: a minimum-ionising signal (0.6 to 2.5 times the peak) in the predicted plastic bar, both ends of the predicted wall group, and the
   line at least 20 mm inside the cell. The place on the cell comes from one of these:
   - `own`: the chamber's position and angle (A, C, D).
   - `opp`: the line of the opposite chamber (D for B). Nothing from chamber B enters.
   - `wide`: the chamber's position, and a weighted mean of its poor angle, the wall group, the plastic bar, the position along the wall bars and the known spread of the muon slopes. For A, C and D the
     good angle first gets a random error of 0.22, that of B. They then pass through the same steps as B, and `own` tells what the steps do to the map.
   - `scint`: no chamber, only one wall group and one plastic bar. It has no map.
4. `resolution.py`, `maps.py`, `checks.py`: the tests, tables and figures below.

The liquid is never used in the selection or in the position.

## Resolution

| | A | B | C | D |
|---|---|---|---|---|
| beam: edge width at the wall / plastic (mm, `ana`) | 13.1 / 26.6 | 14.8 / 30.5 | 14.4 / 28.9 | 12.4 / 29.1 |
| beam: predicted wall group is the one that fired | 95.0 % | 94.0 % | 93.7 % | 92.7 % |
| beam: predicted plastic bar is the one that fired | 96.7 % | 96.3 % | 96.3 % | 97.0 % |
| run_149, chamber only: right wall group (A, C, D with B's angle error) | 89.0 % | 81.5 % | 88.6 % | 66 % (noise) |
| run_149, chamber only: right plastic bar (same) | 93.1 % | 88.6 % | 92.5 % | 85 % |
| run_149: `wide` minus `own` at the liquid, u / v (mm, 68 %) | 35 / 42 | | 37 / 46 | 39 / 46 |
| run_149: `wide` minus `opp` at the liquid, u / v (mm, 68 %) | 40 / 54 | 54 / 63 (13 muons) | 48 / 49 | |
| run_149: `own` minus `opp` at the liquid, u / v (mm, 68 %) | 16 / 20 | | 17 / 18 | |

So B in run_149 is somewhat worse than the error of 0.22 describes. The direct test on B's liquid has only 13 muons.

## Axes and PMT side

- D's lines predict B's position to 9 mm in u and 10 mm in v (506 of 775 pairs within 60 mm; 102 if either axis of B is mirrored). D's axes are fixed by cosmic timing and PMT positions
  (`COORDINATES.md`), so B's u and v are right. This also shows that B's position is good at 120 V.
- The PMT of B is on top (+v), as recorded. The in-beam map of the liquid has its maximum at the top centre, u ≈ 0 to 50, v ≈ 150 mm (`figures/beam_maps.png`).
  For muons ln(amplitude) rises by 0.29 ± 0.03 per 100 mm of v and by 0.02 ± 0.03 per 100 mm of u. For A the same slope is along u (0.20 ± 0.01), towards its PMT.

## Results

Beam, after 10 ms, accidentals subtracted. "Unbiased": another arm triggered.

| | A | B | C | D |
|---|---|---|---|---|
| wall group lit, unbiased | 94.9 ± 0.3 % | 92.8 ± 1.2 % | 92.6 ± 0.4 % | 93.8 ± 0.5 % |
| plastic bar lit after the wall, unbiased | 63.0 ± 0.5 % | 60.6 ± 1.6 % | 63.4 ± 0.5 % | 64.1 ± 0.7 % |
| liquid lit, all late tracks (mostly electrons, NOT a muon efficiency) | 4.9 % | 5.4 ± 0.1 % | 0.1 % | 1.9 % |

Muons, efficiency of the liquid. Errors are binomial. Accidentals (same window, 480 ns earlier): one in 4297 `own` muons, one in 5714 `wide` muons, none for B.

| sample | A | B | C | D |
|---|---|---|---|---|
| C4 table through this code (published: 298/535, 81/581, 111/308) | 298/535 | | 81/581 | 111/308 |
| `own` | 1164/2103 = 55.3 ± 1.1 % | | 190/1706 = 11.1 ± 0.8 % | 176/488 = 36.1 ± 2.2 % |
| `wide` | 1314/2425 = 54.2 ± 1.0 % | **438/656 = 66.8 ± 1.8 %** | 227/2005 = 11.3 ± 0.7 % | 210/628 = 33.4 ± 1.9 % |
| `opp` | 34/106 = 32 ± 5 % | 35/47 = 74 ± 6 % | 7/142 = 5 ± 2 % | |
| `scint` | 54.7 ± 0.6 % | 71.4 ± 0.5 % | 14.4 ± 0.4 % | 41.0 ± 0.5 % |

The CSV for B has 468/697: the 656 `wide` muons plus the `opp` muons, which use the better D line where both exist.
Variations of the tag move B between 64 and 71 % (`checks.txt`).

Map of B: 77 % for |u| < 150 mm, 24 % (14/58) in the column at −u and 36 % (31/85) in the column at +u. Around the top centre it is 93 to 100 %. C, the other cell with the PMT on top, has the same shape
at a lower level (2, 14 and 4 %).

Closure of the method: the `own` map predicts the `wide` sample to 1 % (A), 4 % (C) and 4 % (D) in total. Single squares differ by 5 to 6 points on average. In C, whose light falls steeply, the smearing moves
several squares by more than their statistical error.

## Limits

- **Outer columns of B.** The 11 muons with a D line in the column at +u fire 8 times, against 36 % in `wide`. The in-beam map and cell C support a real fall towards the sides, but its size is uncertain.
- The efficiency depends on the slope of the muon, because the threshold (16 mV, about 5 photoelectrons) cuts into the signal. Compare arms only within one row of the table.
- `opp` muons are nearly horizontal. For A they fire less often than the `own` map predicts at the same slopes (29 against 44 ± 4). We have no explanation. For C the two agree (7 against 7).
- The tag needs the plastic and the wall in front, as in C4. A muon that misses the plastic (400 × 300 mm) is not in the map, so the map has few muons at |v| > 150 mm.
- D has much noise in run_149, so its row of the resolution table is not a measure of the chamber.
- The map is not unfolded. In `wide`, wall group and plastic bar enter both the position and the tag. The closure on A, C and D covers this.
- In-beam tracks cannot give a muon efficiency: cuts on direction, time and the opposite arm leave at most 10 to 20 % muons (test on A, whose muon efficiency is known).
- run_103 (4.3 h of beam-off n_TOF data, B at about 9 µm/ns) could add muons. It has no clock match yet, and its n_TOF files are not local.

## Rerun

    bash ntof_scint_stack/arm_b/run_all.sh        # about 12 minutes, at most 4 processes

Output in `$WORK_DATA/ntof_arm_b/`: `ntof_muon_eff_B.csv` (arm,i,j,n,fired; 75 mm squares, i along u, j along v), `ntof_muon_eff_like_for_like.csv` (all arms, `wide`), `ntof_muon_eff_own.csv`,
`summary.csv`, `overall.csv`, `resolution.csv`, `axes.csv`, `liquid_position.csv`, `pmt_side.csv`, `checks.txt`, `figures/`, `scint/ana/` (in-beam tables of B).
Nothing outside this folder and that directory is written.
