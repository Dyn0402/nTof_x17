# The November–December 2025 n_TOF test: what it says about the γ-flash

> **Corrected 2026-12-30 (round 8, role `nov25`).** The November ratios are now normalised with the proton log of n_TOF, which exists. Flash per proton: 5 cm / 20 cm is **1.22 ± 0.02** (not 1.40);
> relative to no target: ³He 1.61 ± 0.04, empty vessel with fibre 1.48 ± 0.04, lead 1.02 ± 0.03, gold 0.98 ± 0.03 (not 1.40, 0.90 and 0.91). In runs without beam-free triggers, the smallest real flashes had been
> subtracted as "no flash". The filled and the empty vessel are most likely different vessels. The numbers further down are the old ones. Details: `$WORK_DATA/ntof_pass2/holistic8/nov25/FINDINGS.txt`.

Date: 2026-12-05. Code: this directory. Caches and figures: `$WORK_DATA/nTof_x17/gamma_flash/earlier/nov25/`
(`cache/`, `out/`). Small tables: `results/`. The raw `.fdf` copies and the decoded ROOT files were deleted at the
end. `fetch.py` and `summarize.py` rebuild them.

## Answer in short

- **Distance.** We moved the two small Micromegas from about 20 cm to about 5 cm from the beam pipe, with no
  target and identical DREAM settings. The flash charge per channel then rises by a factor **1.40 ± 0.03
  (statistical) ± 0.10 (run-to-run)**. The rise is between 1.32 and 1.54, depending on the board and the view.
  So the charge depends only weakly on the distance to the beam. A source on the beam axis that falls as 1/r or
  1/r² would give a factor of 2.5 to 16 for this move. We conclude that most of the no-target charge at 20 cm
  comes from a field that hardly changes over these 15 cm, which means the hall, the collimator and the floor.
  The part that rises toward the axis is about 3–30 % of the charge at 20 cm. The exact share depends on the
  unknown pipe radius and on the assumed fall-off. On its own, a near-axis source (air, beam halo) cannot
  supply the missing ×3 of the no-target simulation. It could supply at most a missing ×1.4.
- **Targets** (same HV and DREAM settings, ratio to no target). The ³He target in its Al container gives
  **1.61 ± 0.04**. The same Al container wrapped in carbon fibre, without the ³He, gives **1.40 ± 0.03**. Pb gives
  **0.90 ± 0.02** and Au **0.91 ± 0.03**. A cap on the beam pipe (30 Nov, another HV) gives **≥ 2.05 ± 0.06**.
  The ³He/Al value agrees with the July capsule/no-target ratio of 1.54. The heavy targets *lower* the charge,
  as 20 mm of Pb did in July (×0.79). Each ratio also carries the run-to-run reproducibility of 1–14 %, and
  railing makes the larger ratios lower bounds.
- **Time structure.** In the clean runs (after the 30 Nov grounding) the mean flash pulse rises like a single
  deposit, but it peaks **65–105 ns later**. Its FWHM is 180–280 ns, against 140–150 ns for a single deposit at
  76 ns peaking. In the quietest run (lowest HV) only 8–9 % of the pulse area lies more than 500 ns after the
  2 % edge. So the bulk of the charge arrives within about 100–200 ns of the first charge. This agrees with the
  July 110 ns delay from onset to the bulk rise. We cannot tell whether 15 % of the charge (the simulation) or
  less than 2 % (July) arrives in the first 40 ns: a 76 ns shaper sampled every 20 ns cannot resolve it. The
  runs at 60 and 40 ns sampling (14–18) and every run before the 30 Nov access carry a beam-synchronous ringing
  of ±20–30 % of the mean pulse. They do not give a usable shape.
- **Resist-voltage dependence.** The flash charge does not follow one exponential. Near the operating point the
  local e-folding is **5–10 V**. It is **12–25 V** at 20–30 V lower, and the curve steepens upward. This is two
  to six times steeper than July's chamber A (34–36 V from 285 to 435 V). The steepening is in the same
  direction that railing would hide, so it is real.
- **SiPM recovery** (run 46, SiPMs straight into the gain-2 stage): the SiPM level stays at saturation for
  about 0.5 ms after the flash. It falls to half at about 3–5 ms and is back at the baseline at about 8–10 ms.
  This agrees with the logbook's "~10 ms". Through the CSA and shaper (run 47) the SiPMs never leave saturation.
- **n_TOF DAQ, 3 Dec.** The 8 plein strips were digitised as detector **`MGAS`** (8 channels, S014,
  EAR2/X17_TEST) in n_TOF runs **222708–222715**. The raw waveforms still exist (19.5 GB). They do not contain a
  measurable flash charge. The expected avalanche signal on 50 Ω is about 7 µV. A beam-synchronous ringing of
  about 70 µV at the flash time, which is pickup, dominates the waveforms.

## The setup, and what had to be fixed in the logbook

- There are two RD5 test boards of 128.5 × 154 mm: "plein" (a continuous resistive layer) and "strip"
  (resistive strips). Gas Ar/CF4/iC4H10 88/10/2. The Micromegas are on FEU 5 with 7 DREAM connectors (448
  channels). The connector map comes from Dylan's `plot_waveforms_array.py` (11 Dec 2025): strip x = connectors
  1–2, strip y = 3–4, plein x = 5, plein y = 6–7. No record says which physical direction each view measures in
  the hall, so "x/y" are labels only. The RD5 drift gap is not recorded. The measured single-deposit pulse is
  only slightly wider than the shaper alone (below), so the drift gap is small (a few mm).
- **DREAM register 1 settles the peaking time.** We decoded it high word first, with
  `nTof_x17_DAQ/dream_scripts/dream_register_reader`. All PS-trigger runs up to 77 use `0x881FD003`, which is
  76 ns peaking with a 50 µs CSA. From run 78 the setting is `0x891FD023`, which is 180 ns with a 50 µs CSA. This
  is the same analog chain as July's run_6. The self-trigger runs use `0x091FD023`: 180 ns with a 5 µs CSA. The
  logbook says run 81 used `0x8C1F` and calls it "garbage, misinterpreted register". In fact `0x8C1F` changes only
  the HIT width (a discriminator setting). Its analog chain is identical to run 80, so run 81 is a valid control
  run.
- To convert ADC to charge we use the MX17_Geant DREAM shaper model, as in `dream_lowgain`. The unit-peak
  response has an area of 306.1 ns at 180 ns peaking and 129.3 ns at 76 ns peaking. The scale is 4096/range ADC
  per fC (20.5 at 200 fC, 6.83 at 600 fC). The area is summed over the 3 µs after the onset. Channels that reach
  4090 ADC are railed. Their area is clipped, so every mean is a lower bound. We also give the rail fraction and
  the rail duration. The baseline is the per-event median of the 0.2–0.5 µs before the flash. The same channel's
  mean in the triggers without a flash is subtracted. There is no pulser calibration, and the ±20 % (possibly up
  to a factor 2) scale uncertainty of `dream_lowgain` applies. Ratios between runs with the same settings do not
  depend on it.
- The PS trigger also fires on cycles without an n_TOF pulse. These "no-flash" triggers are 1–50 % of each run.
  We separate them by the per-event sum, which is bimodal. The flash events themselves form **one broad
  distribution**, with a factor of about 5 between its 10th and 90th percentiles and no split into dedicated and
  parasitic pulses. Consecutive pulses are uncorrelated (r = 0.06, −0.12). Single events show that a few large
  deposits on a few connectors dominate each pulse (`out/look/run84_events.png`). This is expected for a 0.02 m²
  chamber, and it agrees with deposits of thousands of electrons from fast neutrons. We have no bunch-intensity
  record for these dates, so the beam mix of each run is unknown.
- **Run-to-run reproducibility** comes from four control pairs. Runs 58 and 59 differ by 1 %. Runs 69 and 72
  (15 h apart) differ by 6 %. Runs 36+37 and 39 differ by 5 %, possibly after a +5 V change. Runs 80 and 81
  differ by 14 %. Within one run the charge is stable to ±3 % over 15 h (run 63). Run 84 drifts by −10 % in its
  last file. We use 1–14 % as the systematic of a single-run comparison.
- Logbook claims we tested. "Run 58: somehow gain looks much larger" (HV filters added at the same nominal HV):
  the MM flash charge is ×1.12 ± 0.07 against run 51, which is within the reproducibility. "Run 79: with ~200 ns
  shaping MMs saturated even with no target" is confirmed: 26–76 % of channel-events rail per connector at 200 fC
  and 180 ns, against 5–38 % at 76 ns. The plein y connector removed for the n_TOF DAQ is **connector 6**
  (DREAM channels 320–383). It is dead from run 69 on.

## 1. Distance (runs 80, 81 at ~20 cm against run 84 at ~5 cm)

**What changed.** The access between runs 83 and 84 moved the MMs from about 20 cm to about 5 cm from the beam
pipe. The logbook records no other change. The `cfg_cpy` of runs 80 and 84 are byte-identical: 600 fC, 180 ns,
50 µs CSA, 500 × 20 ns, latency 12, PS trigger. The HV was last set on 1 Dec. There was no target. The beam mix
is unknown.

| set | flash events | mean fC/ch (lower bound) | rail fraction | rail duration | event RMS / mean |
|---|---|---|---|---|---|
| run 80 | 597 | 171.5 ± 3.9 | 0.081 | 223 ns | 0.56 |
| run 81 | 420 | 195.5 ± 4.6 | 0.079 | 228 ns | 0.48 |
| run 84 (files 0, 3, 6, 9 of 10) | 1247 | 253.2 ± 3.0 | 0.109 | 225 ns | 0.41 |

| ratio 84 / 80+81 | strip x | strip y | plein x | plein y | all |
|---|---|---|---|---|---|
| mean charge | 1.32 ± 0.03 | 1.39 ± 0.03 | 1.54 ± 0.07 | 1.53 ± 0.08 | **1.40 ± 0.03** |
| unrailed channels only | 1.34 | 1.41 | 1.67 | 1.56 | 1.43 |

- Against run 80 alone the ratio is 1.48. Against run 81 alone it is 1.30. The difference between the two
  reference runs is the run-to-run systematic, so the factor is 1.4 ± 0.1. Railing rises from 8 % to 11 %, so
  the true ratio is slightly above these lower bounds. The rail duration (225 ns) does not change.
- The quantile ratio is not constant. It falls from 1.85 at the 10th percentile to 1.27 at the 90th
  (`results/distance_qq.csv`). The small pulses grow most, and the event-to-event spread falls from 0.53 to 0.41.
  This is what we expect if the move adds many deposits to every pulse. With 1.4 times more deposits, Poisson
  statistics predict a spread of 0.45.
- Across each board the after/before ratio varies by ±20 %. In strip x it goes from 1.41 to 1.22 by quarter of
  the board. In strip y it goes from 1.25 to 1.63. So one edge of each board gains more, which is consistent
  with that edge being closer to the pipe. The mounting orientation is not recorded, so we cannot turn this into
  a radial profile.
- The time profile of the pulse does not change with the move (`out/distance/distance_timeprofile.png`). In
  strip y the deconvolved t50 is 294–304 ns before and after. The fraction of the area after 1 µs is 0.12 before
  and 0.13 after.
- **Interpretation.** We model the charge as Q = H + B(r), with H a hall field and B a beam-axis source. We call
  the pipe-wall-to-axis distance R. With R = 0, the observed 1.4 gives an axis share at 20 cm of 13 % for 1/r and
  2.6 % for 1/r². With R = 5 cm, the axis share is 27 % for 1/r and 7 % for 1/r². In the July simulation the
  no-target charge is short by a factor 1.4–3 (30–67 % of the measured charge is missing). A missing near-axis
  term of 30 % is just compatible with these data. A missing 67 % is not. The rest of the deficit must come from
  a source that is nearly flat over 5–20 cm from the pipe, which means the hall, the collimator or the floor.
- **Caveat.** The 600 fC data (runs 80–84) were taken only with no target. The two positions are 2.5 hours
  apart, with unknown beam mixes. The ±0.1 covers the observed 80/81 difference, but nothing more.

## 2. Targets (200 fC, 76 ns peaking, connectors 1–5 and 7)

| set | runs | flash events | mean fC/ch | rail | ratio to its "none" |
|---|---|---|---|---|---|
| none | 58, 59 | 323 | 186.3 ± 4.0 | 0.16 | 1 |
| ³He 2 bar in Al container | 62 | 602 | 299.1 ± 3.4 | 0.26 | **1.61 ± 0.04** (per connector 1.41–1.92) |
| Pb | 63 | 1509 | 168.4 ± 2.1 | 0.14 | **0.90 ± 0.02** (0.78–1.05) |
| Au | 64 | 759 | 170.3 ± 2.9 | 0.14 | **0.91 ± 0.03** (0.83–1.02) |
| Al container + carbon fibre (empty) | 69 | 593 | 251.5 ± 3.4 | 0.22 | 1.35 ± 0.03 |
| same | 72 | 815 | 266.0 ± 3.0 | 0.23 | 1.43 ± 0.04 |
| same | 69 + 72 | 1408 | 259.9 ± 2.3 | 0.23 | **1.40 ± 0.03** (1.23–1.75) |
| ³He/Al against the empty Al+C container | | | | | 1.15 ± 0.02 |
| none, 30 Nov (cap removed) | 36, 37 | 562 | 292.9 ± 5.1 | 0.26 | 1 |
| cap on the beam pipe | 35 | 36 | 600.2 ± 13.8 | 0.66 | **≥ 2.05 ± 0.06** |
| none, 30 Nov, maybe +5 V | 39 | 380 | 308.9 ± 6.3 | 0.27 | 1.05 ± 0.03 |

- The order of the runs is: none (1 Dec), ³He (2 Dec), Pb (2–3 Dec, overnight), Au (3 Dec), Al+C (3 and 4 Dec).
  A slow gain drift cannot produce the pattern 1 → 1.6 → 0.9 → 0.9 → 1.4. Each run is stable to ±3 % within
  itself.
- The Q-Q ratios (`results/targets_qq.csv`) show how the distribution changes. Pb and Au lower mainly the small
  pulses: 0.72 at the 10th percentile and 0.99 at the 90th. The light container raises every quantile:
  1.55 → 1.31 (Al+C) and 1.95 → 1.41 (³He/Al). The ³He/Al and Al+C distributions are also narrower (event RMS
  0.28–0.33 against 0.39–0.48), as for the move closer to the beam.
- **The fast-neutron picture.**
  - A low-Z container in the beam next to the chambers adds 40–60 %. In the fast-neutron picture this happens
    because fast neutrons scatter in it and knock out protons. A photon-dominated flash would instead gain most
    from the high-Z targets.
  - Au and Pb lower the charge by about 10 %. This agrees in sign with July's 20 mm Pb (×0.79). It suggests that
    part of the charge is made by the beam downstream of the target position, which a heavy target partly
    shadows or removes. Neither target thickness is recorded, so this cannot be made quantitative.
  - The cap on the beam pipe at least doubles the charge.
- The 1.15 between ³He/Al and the empty container is close to the reproducibility (up to 14 %). Two bar of ³He
  is too little mass to add 15 %. Most likely the two assemblies were not identical (the "gas tube"), or the beam
  mix differed. We do not claim a ³He effect.

## 3. Time structure

- **Runs 14–33** (MMs horizontal on the floor, before the grounding of 30 Nov) carry a beam-synchronous ringing of
  ±20–30 % of the mean pulse, with a period of about 150–300 ns (`out/timeprofile/run_14.png`, `run_21.png`). At
  60 ns sampling (runs 14, 15, 17) the 76 ns shaper is also under-sampled. Run 19 has the flash at the last
  samples of the window. These runs give the flash position (logbook: sample 171 at 60 ns, 253 at 40 ns, 491 at
  20 ns, confirmed). They do not give its shape. Note that the latency counts in read-clock units: one latency
  step is 60 ns at 60 ns sampling and 40 ns (two samples) at 20 ns sampling.
- **Single deposit, measured.** We take isolated pulses 3–9 µs after the flash (`singles.py`). At 76 ns peaking
  (runs 58, 63, 72, strip boards, 340–1640 pulses per view) they have a 10–90 % rise of 80–84 ns, 124–128 ns from
  the 2 % edge to the peak, and a FWHM of 140–152 ns. The shaper model alone gives a FWHM of 127 ns. At 180 ns
  peaking (run 84) they have 202–208 ns to the peak and a FWHM of 278–302 ns; the model gives 299 ns.
- **Flash, mean pulse of unrailed channel-events** (`timeprofile.py`, `results/timeprofile.csv`):

| run | condition | view | 2 % → peak | FWHM | area after 500 ns |
|---|---|---|---|---|---|
| 55 | 76 ns, lowest HV (rail 2–3 %) | strip x / y | 225 / 193 ns | 220 / 180 ns | 9 / 8 % |
| 53 | 76 ns, −20 V | strip x / y | 209 / 193 ns | 220 / 180 ns | 16 / 9 % |
| 58 | 76 ns, operating HV, none | strip x / y | 222 / 208 ns | 260 / 280 ns | 30 / 15 % |
| 63 | 76 ns, Pb | strip x / y | 209 / 195 ns | 260 / 240 ns | 29 / 13 % |
| 49 | 76 ns, +10 V | strip x / y | 279 / 246 ns | 400 / 400 ns | 47 / 41 % |
| 84 | 180 ns, 5 cm | strip x / y | 308 / 300 ns | 400 / 400 ns | 37 / 28 % |
| single deposit | 76 / 180 ns | strip | 124–128 / 202–208 ns | 140–152 / 278–302 ns | 0 % |

- The flash peaks 65–105 ns after a single deposit would, at both peaking times. Its excess width, taken in
  quadrature, is 100–165 ns FWHM at the lowest HV (76 ns). So most of the charge arrives within about 100–200 ns
  of the first charge. In July the strip took 110 ns from the onset to 50 % of its early plateau.
- **The long tail grows with the HV.** The area after 500 ns rises from 8–9 % (run 55) to 41–47 % (run 49). This
  is not an arrival-time effect. A true arrival distribution does not depend on the gain. It comes from the
  selection: at high gain the channel-events with the most prompt charge rail and are excluded, so the
  "unrailed" mean is biased toward late charge. The low-HV value (8–9 % after 500 ns) is the least biased.
- **The prompt fraction cannot be resolved.** Non-negative deconvolution with the measured single pulse
  (`deconv.py`) gives 0.3–30 % of the charge in the first 40 ns, depending on the view and the run. It is unstable
  at the leading edge. A 76 ns shaper sampled every 20 ns cannot separate a component within 40 ns from a rise
  over 100–200 ns. So these data neither support nor exclude the simulation's 15 % in 40 ns.
- **Profile, horizontal against vertical.** No record says which view measures height after the boards were
  mounted vertically. The ratio of the normalised channel profile vertical/horizontal (runs 36, 37, 39 against
  21, 22, 30) is flat in strip y and plein y (slope −0.07 to +0.37 per board, RMS 0.3). In strip x it falls by
  about 25 % across the board, from quarter 1 to quarter 4. These pairs also differ in HV and in the early-run
  ringing. A same-condition pair (59/58) has an RMS of 0.08 and no slope. So any height dependence over the
  13–15 cm of a board is at most about 25 %, of unknown sign. The profiles themselves are dominated by fixed
  hot regions of each board, which are the same in every run (for example plein x channels 32–52 and plein y
  channels 80–92, at about 3 times the rest; `out/distance/distance_profiles.png`). These are gain
  non-uniformities, not flash geometry.

## 4. Resist-voltage dependence

- **Scan B** (runs 49–55, MMs vertical): strip R1 = R2 from 500 to 470 V and plein R2 from 470 to 440 V, in
  5 V steps. The local e-folding voltages, from the highest step down, are:
  - strip: 7.7, 11.1, 10.1, 20.9, 15.6, 23.1 V (connector 1), and alike for connectors 2–4;
  - plein connector 5: 10.8, 11.8, 5.4, 15.6, 16.8, 23.8 V;
  - plein connector 7: 7.8, 7.7, 3.6, 13.5, 10.6, 11.0 V.
- Fits restricted to points where fewer than 5 % of channel-events rail give V_e = 18.0 ± 1.8 V (plein
  connector 5, 440–455 V) and 11.7 ± 1.6 V (plein connector 7, 440–455 V). Plein connector 6 gives
  6.2 ± 0.3 V over 440–465 V, with χ² = 24/4.
- **Scan A** (runs 30–33, horizontal, −0/−5/−10/−15 V, absolute values not written down): local V_e is 4–9 V
  near nominal.
- **Interpretation.**
  - The curve steepens toward the operating point, and railing at the top (up to 50–70 % of channel-events)
    can only flatten it. So the steepening is real.
  - The steepening is consistent with large deposits approaching streamer or discharge precursors.
  - In July's chamber A the DREAM charge followed one exponential with 34–36 V from 285 to 435 V. Only the HV
    supply current rose with about 10 V.
  - Therefore the RD5 flash charge near the operating point responds 2–6 times more steeply than July's chamber.
    It looks more like July's supply current than like July's DREAM charge.
  - The beam mix of each 8-minute run (±1–14 %) limits each local slope to about ±3 V.
- Run 51 (strip 490 V, plein 460 V) and the later runs 58/59 at the same nominal voltages agree within 12 %.

## 5. SiPM recovery (brief; runs 45–47, self-trigger on the MMs, FEU 6)

After every flash the DAQ records a burst of self-triggers. We take the first trigger as the flash time.

| run | SiPM path | saturated until | half level | at baseline |
|---|---|---|---|---|
| 46 | straight to gain 2 (1159 bursts) | ~0.5 ms | ~3–5 ms | ~8–10 ms |
| 45 | same, 400 samples (only 33 late events) | — | — | at baseline by 50 ms |
| 47 | through CSA + shaper | never leaves saturation (0–150 ms) | — | — |

In run 46 the events between 30 and 150 ms after a burst start are saturated again. We cannot tell from these
data whether this is a second beam pulse or a mis-assignment of bursts (`out/sipm/sipm_recovery.png`).

## 6. Plein strips on the n_TOF DAQ (3 Dec 2025)

- The logbook says "Removing Y1 of plein (5, 6) and connecting to nTof daq ... middle 8 strips (64, 63, ...)".
  In EAR2/X17_TEST (`/eos/experiment/ntof/DAQ/2025/EAR2/X17_TEST/`) the detector **`MGAS`**, with 8 channels
  (S014 card, `chan` 1–8), appears in runs **222708–222715**. The MODH crate and module words put channels 1–4 on
  one card and 5–8 on another. This matches the logbook's two groups of four, under "4679" and "4684". Those two
  numbers are therefore probably the serial numbers or ids of the two digitiser cards, not n_TOF run numbers.
  Runs 222703–222706 (earlier on 3 Dec) have only PKUP, SILI and WALL. Runs 222716–222733 have no raw left. No
  processed (`official/done`) file exists for any run of 222700–222733.
- The raw waveforms are on disk (stream1, sizes in `results/ntofdaq_runs.csv`):

| n_TOF run | UTC end (dir mtime) | stream1 | MGAS settings (MODH) | beam |
|---|---|---|---|---|
| 222708 | 16:27 | 10.06 GB, 3 files | 1 GS/s, 504 mV FS; one block of 100 M samples per event | no beam (PKUP flat) |
| 222709 | 16:49 | 2.77 GB, 100 files | 1 GS/s, 504 mV, 30 µs flash block | no beam |
| 222710 | 16:57 | 0.33 GB, 4 files | 1 GS/s, 504 mV | beam |
| 222712 | 17:00 | 4.45 GB, 1 file | 1 GS/s, 103 mV, ZS threshold ~0 (whole window) | beam (1 event read) |
| 222713 | 17:15 | 0.61 GB, 7 files | 103 mV | beam |
| 222714 | 17:29 | 0.98 GB, 9 files | 250 MS/s, 103 mV | beam |
| 222715 | 17:36 | 0.26 GB, 4 files | 250 MS/s, 103 mV | beam |

  These runs are at 17:27–18:36 CET, between DREAM runs 67 and 68, as the logbook says. Total: 19.5 GB.
- **First mean pulse** (`mgas_meanpulse.py`, 20 events per run from the first file, mean of the 8 strips;
  `out/ntofdaq/mgas_mean_pulse.png`).
  - With beam there is a reproducible damped ringing, period about 150–200 ns and amplitude about ±70 µV,
    starting at 11.65 µs in the window. This is 1.6 µs before the PKUP edge, which is the γ-flash arrival time
    (July: the strip onset is 1.72 µs before the PKUP peak). The no-beam run shows no such feature.
  - The integral over 11.4–12.8 µs is −0.15 to −0.31 pC per strip, against 0.00 ± 0.03 pC in a late control
    window.
  - The DREAM measured 40–58 fC per strip per flash (0–3 µs) on these strips in runs 63 and 64. That charge
    would give about 7 µV on 50 Ω. The ringing is ten times larger and oscillates, so it is pickup. The
    avalanche signal is below the pickup.
  - The MGAS data therefore do not measure the flash charge on these strips. We did not do a full analysis.

## What this does not establish

- The absolute gain of the RD5 boards and their drift gap. All charges are avalanche charge on DREAM channels,
  with the ±20 % (up to ×2) scale uncertainty, and lower bounds where channels rail. So no primary-electron
  number can be compared with the simulation.
- The beam intensity of each pulse. Every comparison assumes the same beam mix, up to the 1–14 % reproducibility
  measured on the control pairs.
- The distance to the beam axis, the pipe radius and the board orientation. So the distance result is a ratio
  for "about 20 cm → about 5 cm from the pipe". The share of a near-axis source is model-dependent (3–30 %).
- The thicknesses of the Pb and Au targets, and the exact build of the ³He and empty-container targets.
- Any charge arriving within 40 ns (unresolved with 76 ns peaking), and the time structure of runs 14–33
  (ringing).
- The flash charge of the 8 MGAS strips (pickup-dominated). We give only an inventory.
- Self-trigger runs (28, 29, 34, 41–48, 56, 57, 60, 61, 65–68, 71, 77, 78, 82, 83, 85, 86) were not analysed.

## Scripts (this directory)

| script | does |
|---|---|
| `fetch.py` | copies cfg/logs (`small`) and selected `.fdf` files from EOS (adler32) |
| `runtable.py` | run table from the `cfg_cpy` and RunCtrl logs, with decoded register 1 → `results/runtable.csv` |
| `nov_io.py` | decoder call (mm_strip_reconstruction `build-r6404-g4114/decoder/decode`), cube loading, connector map, `.prg` pedestals |
| `summarize.py` | per-event, per-channel cache (baseline, peak, area, rail) → `cache/run_<N>.npz` |
| `analyze_runs.py` | event classes and per-run, per-group summary → `results/run_summary.csv`, `run_channel_profile_*` |
| `distance.py` | Q1 → `results/distance*.csv` |
| `targets.py` | Q2 → `results/targets*.csv` |
| `timeprofile.py`, `singles.py`, `deconv.py` | Q3 → `results/timeprofile.csv`, `singles*.{csv,npz}`, `deconv.csv` |
| `hvscan.py` | Q4 → `results/hvscan*.csv` |
| `sipm.py` | Q5 → `results/sipm_recovery*.csv` |
| `ntofdaq_inventory.py`, `mgas_meanpulse.py` | Q6 → `results/ntofdaq_*.csv`, `mgas_meanpulse.csv` |

Data read: runs 13–22 (first file), 30–33, 35–39, 45–47, 49–55, 58, 59, 62 (all), 63 (files 0, 7, 14, 21),
64 (0, 2, 4), 69 (0, 2), 72 (0, 3, 5), 79–81 (all), 84 (0, 3, 6, 9).

## Figures (`$WORK_DATA/nTof_x17/gamma_flash/earlier/nov25/out/`)

- `distance/distance_distributions.png`: per-event flash charge in runs 80, 81 and 84, and the quantile ratio
  84/80 and 84/81.
- `distance/distance_profiles.png`: charge and rail fraction per channel before and after the move, per view.
- `distance/distance_timeprofile.png`: mean pulse per connector before and after the move.
- `targets/targets.png`: mean charge per target set, and the per-event distributions.
- `hvscan/hvscan.png`: charge per connector against the resist voltage, scans A and B.
- `timeprofile/run_<N>.png`: mean unrailed flash pulse per view against the DREAM single-deposit model.
  Runs 14 and 21 show the ringing; runs 55 and 58 are clean.
- `deconv/overview.png`, `deconv/deconv_<run>_<view>.png`: deconvolution fits and cumulative arrival profiles.
- `sipm/sipm_recovery.png`: SiPM level and rail fraction against the time since the flash.
- `ntofdaq/mgas_mean_pulse.png`: MGAS mean of 8 strips with and without beam, and a zoom on the flash time.
- `look/run84_events.png`: eight single flash events of run 84, per connector.
- `classes/run_<N>.png`: per-event sums with the flash / no-flash threshold.
