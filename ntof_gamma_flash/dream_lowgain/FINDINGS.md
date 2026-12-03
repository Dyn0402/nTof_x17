# DREAM run_6 (4 July 2026): does lowering the resist voltage get the flash out of saturation?

Date: 2026-12-03. Code: this directory. Data and caches: `$WORK_DATA/nTof_x17/gamma_flash/dream_lowgain/`.
Figures and the full scan table: `$WORK_DATA/nTof_x17/gamma_flash/out/dream_lowgain/`. Small tables: `results/`.

## Answer in short

Lowering the resist voltage gets chamber A completely out of saturation, and chamber D mostly out. Chambers B and C
never leave saturation. For B and C the cause is not the avalanche. Their channels rail on electromagnetic pickup at
every voltage of the scan, and they also rail in the 0 V background runs. In chamber A the integrated flash charge
falls as a single exponential, with an e-folding of 34–36 V, from 435 V down to about 285 V. Below about 285 V the
charge reaches the level of the pickup. We see no gain-1 plateau above the pickup floor of roughly 1 fC per channel.
For this reason the primary (gain-1) charge per channel is not measured directly. It can only be expressed as a
function of the unknown absolute gain, or through a gain model, and the models disagree.

## What run_6 is

- Trigger on the PS pickup, 400 samples of 20 ns, no zero suppression, **no target in the beam**. Gas
  Ar/CF4/iC4H10 88/10/2. Drift 800 V.
- The resist voltage was lowered in 10 V steps, from `resistdrop0` (A 535, B 530, C 530, D 510 V) to
  `resistdrop310` (225/220/220/200 V). `resistdrop320` contains no data.
- FEU map: A x = 3, A y = 4; B x = 5, y = 6; C x = 7, y = 8; D x = 1, y = 2.
- Each sub-run has about 88 flash triggers: 42 dedicated pulses (about 8.5e12 protons) and 46 parasitic (about
  4.1e12). They were matched to the n_TOF intensity log by timestamp.
- `resistdrop80` has 26 flash events. `resistdrop210` has no event on a proton pulse and is excluded.
  `resistdrop220` has 31.

## Method

`fetch.py` copies the data from EOS. `summarize.py` builds per-event caches of peak, rail flags and the area over
0.24–3 µs. The pedestal comes from the day's pedestal `.prg`, because the pre-flash samples carry an event-dependent
oscillation of ±50–100 ADC. `scan_table.py` builds the table, using median voltages after the first 15 s of each
sub-run. `gain_curve.py` subtracts the pickup level P, the mean over `resistdrop270–300`, and fits the net charge
N = S − P. `profile.py`, `timeprofile.py`, `fluct.py`, `null.py` and `railtime.py` cover the profile, the time
profile, the fluctuations, the null runs and the rail-time profile.

ADC to charge. The cfg gives 180 ns peaking, a 50 µs CSA, and gain registers 0xFFFF, which the cfg comments call the
600 fC range. `DREAM_SETTINGS.md` (MX17_Geant) also says 600 fC for July. The 200 fC reading is carried alongside
it, and all charges then divide by 3. On the 600 fC range the peak scale is 6.83 ADC/fC. The shaper model's
unit-peak impulse response has an area of 306 ns, so 1 fC gives 104.5 ADC·sample (200 fC: 313.5). The area is used
because the peak has a ballistic deficit: for a 500 ns rectangular current the peak is 0.60 of a delta pulse. The
pole-zero residual changes the area by at most 1–4 %. No pulser calibration exists. The bench shows the gain 10–19 %
below nominal, and the AC strip coupling is unknown. We take at least ±20 %, with the gain possibly up to a factor 2
below nominal.

## 1. Scan table (x view, dedicated pulses; full table in `results/scan_table.csv`)

| drop | A V | A rail | A med. peak | D V | D rail | D med. peak | B, C rail |
|---|---|---|---|---|---|---|---|
| 0 | 535 | 0.99 | 3791 | 510 | 0.92 | 3720 | 0.98–1.00 |
| 50 | 485 | 1.00 | 3792 | 460 | 0.95 | 3720 | 1.00 |
| 70 | 465 | 0.83 | 3783 | 440 | 0.85 | 3711 | 1.00 |
| 80 | 455 | 0.45 | 3616 | 430 | 0.85 | 3710 | 1.00 |
| 90 | 445 | 0.15 | 2464 | 420 | 0.75 | 3696 | 1.00 |
| 100 | 435 | 0.07 | 1769 | 410 | 0.53 | 3642 | 1.00 |
| 120 | 415 | 0.01 | 957 | 390 | 0.20 | 3175 | 1.00 |
| 150 | 385 | 0.00 | 493 | 360 | 0.02 | 2822 | 1.00 |
| 200 | 335 | 0.00 | 398 | 310 | 0.00 | 2485 | 1.00 |
| 310 | 225 | 0.00 | 377 | 200 | 0.00 | 2351 | 1.00 |

"Rail" is the fraction of channel-events that reach the upper rail. The D peaks at low voltage, and the A peaks
below 335 V, are pickup.

The A resist current above leakage rises from 0.003 µA at 475 V to 2.98 µA at 535 V, an e-folding of about 10 V.
The DREAM charge rises with an e-folding of 34 V. So in this gas and at these voltages the supply current is not
proportional to the prompt avalanche charge. This comparison is limited by the monitor resolution at low current.

## 2. Gain curve of chamber A

Net charge per channel, dedicated pulses, 600 fC reading, in fC:

| V | x | y |
|---|---|---|
| 435 | 448 | 474 |
| 415 | 250 | 263 |
| 385 | 103 | 109 |
| 355 | 40 | 44 |
| 335 | 23 | 25 |
| 305 | 4.3 | 8.3 |
| 285 | 0.3 | 3.8 |
| 275 | −1.0 | 2.0 |

The e-folding is 33.7 / 35.6 / 34.0 / 34.7 V (x dedicated, x parasitic, y dedicated, y parasitic). The local slopes
are 28–37 V, with no curvature. The pickup level is +5.2 ± 0.9 (x dedicated), −2.2 (x parasitic), +1.1
(y dedicated) and −2.0 (y parasitic) fC per channel, and it scatters by 0.4–1.1 fC between sub-runs.
`resistdrop310` jumps by −3.7 fC. A starts to rail at 445–455 V, and above 475 V the mean area saturates at about
900–1100 fC. The D fits are poor: the pickup is 47–169 fC and moves by 5–10 fC between sub-runs. B and C have no
un-railed points.

The data measure Q1·(G(V) − G(225–265 V)), not Q1·G(V). Any gain-1 plateau is subtracted together with the pickup.

## 3. Primary charge

- **Model-light statement.** Q1 = 8.8 pC / G(535 V) per channel (x, dedicated; 2.9 pC at 200 fC). A primary charge
  of 50–100 fC per channel would need G(535 V) = 90–180.
- **Garfield shape × k** (k = 1.38–1.50): Q1 = 2.6 / 2.0 / 3.0 / 1.7 fC per channel. The implied G(535 V) is
  2,300–4,500 and G(250 V) ≈ 2. This extrapolates Garfield below its 400 V range.
- **Free Korff fit** with a profile χ² on Q1: for parasitic pulses the best value is 1.1 and 1.0 fC, with a
  Δχ² < 4 range of 0.2–3.4 fC. For dedicated pulses y is unconstrained between 1.4 and 170 fC, and x prefers below
  0.2 or above 100 fC (χ² 30/15). The fitted Korff B then reaches 2.3e5 V/cm, which is above the textbook value for
  argon.
- **Conclusion.** Q1 is not determined. The smooth fits give 1–3 fC per channel (0.3–1 fC at 200 fC). This is
  model-dependent.
- **Per chamber at 415 V.** x collects 128 pC over 511 channels and y 115 pC over 435 channels. Corrected for the
  dead connector, y is about 125 pC, which agrees with an equal x/y split. The total is about 250 pC, or about
  300 pC with the 85 % imaging fraction. At gain 1 with the Garfield Q1 this is 2.5–3.5 pC, which is 1.6–2.2e7
  electrons (1 fC = 6,242 electrons).
- **What a channel measures at gain 1.** The field ratio is about 56, so the mesh transparency is close to 1. It
  falls at the lowest voltages, so "gain 1" is not a clean plateau. The area avoids the ballistic deficit, and the
  AC coupling changes it by at most a few percent. The ion signal (100–200 ns) is inside the 3 µs window.

## 4. Spatial profile (A at 415 V, D at 360 V, dedicated pulses)

- **Orientation.** y_map is up, which is the beam direction (downstream). x_map runs along −u, with
  u = −(x_map − 199.29). U_HAT is +x for A, +z for B, −x for C and −z for D. For A, x_map = 0 is global
  x ≈ +183 mm. The beam axis projects at x_map 182.9 (A), 183.5 (B), 182.0 (C), 183.8 (D).
- **A x.** Mean 243 fC. The strongest strip over the mean is 1.24 and the weakest 0.86. The interior (30–390 mm)
  has 9 % RMS and a range of 0.85–1.20. Below x_map 25 mm the charge is 1.9 times the interior (peak about 2.5
  times, decaying over about 10 mm). The far edge is about 1.15 times. The centroid is 200.8 mm, but the profile is
  too flat for it to mean a beam position. The quadratic curvature is +0.17, a slight bowl.
- **A y.** Mean 273 fC. The strongest over the mean is 1.12 and the weakest 0.93, with 6 % interior RMS. The
  profile is flat (curvature +0.04). The passivated band at 0–18 mm reads 0.27 of the interior. The
  dedicated/parasitic ratio is 1.91 (x) and 1.99 (y), against 2.06 in the log.
- **D.** Steps at the connector boundaries, so the profile is pickup and electronics. Its dedicated/parasitic
  ratio is 1.36–1.42. It is not used. B and C have no profile.
- **Disconnected in run_6.** Connector 8 of A y (FEU 4) and of B y (FEU 6). A x connector 8 is alive on this date.
- **Rail-time profile.** This is a negative result. The time at the rail follows the connector and chip structure,
  and the rail duration is flat at 340–390 ns.

## 5. Time profile (A)

The charge signal starts 0.35–0.45 µs after the trigger, peaks at 0.84–0.92 µs and is back to zero by about
1.4 µs. The FWHM is 0.4–0.5 µs. A rectangular-current fit gives T = 450–460 ns (x) and 510–530 ns (y), with χ²/ndf
2–7, so the rectangle is only approximate. Dry-gas Magboltz at 267 V/cm gives 81 µm/ns, so 371 ns for 30 mm. The
measured T is 20–40 % longer. Diffusion, the gap of A (28–31 mm), the flash duration, and possibly a trace of water
all enter. The shape does not change between 355 and 435 V, so there is no sign of space charge. x and y have the
same shape. The D fits are dominated by pickup.

## 6. Null runs (run_4, run_5: 3 July, Ar/CO2 70/30, 0 V, beam on)

run_5 has 144 dedicated, 33 parasitic and 100 no-beam triggers. The classes come from the DREAM pickup amplitude,
because the beam log does not cover the start of run_5. The run_5 HV was fully at 0 V only from 14:20:47, about
2.5 minutes in. The no-beam triggers are flat, so the pickup is caused by the beam pulse. The null waveforms have
the same shape as run_6 at low voltage, in every chamber. B and C rail in the null too. In A the run_6 low-voltage
pickup is 0.65 (x) and 0.73 (y) times the null. A template fit between run_4 and run_5 fakes ±2–3 fC per channel.
Between run_6 and run_5 it gives −23 (x) and −11 (y) fC, which is unphysical. So the null does not bound Q1.

## 7. Fluctuations

- **A.** The view sum varies by 10–11 % (dedicated) and 14–16 % (parasitic). The logged intensity varies by
  0.4–0.8 % within a class, with a correlation between −0.3 and +0.07 against the charge. The pickup contributes
  about 1–2 %.
- The x–y correlation of the view sums is 0.95–0.98, so the fluctuation is real charge or gain.
- Per channel the RMS over the mean is 29–41 % (dedicated) and 43–56 % (parasitic). Adjacent channels correlate at
  0.9. Channels more than 200 apart correlate at 0.01–0.08, consistent with a 10 % common part.
- The summed dedicated/parasitic ratio is 1.80–1.99, against 2.06 in the log.
- **D.** The x–y correlation is 0.07–0.12 and the ratio 1.2–1.4. D is dominated by pickup.

## Assumptions

1. The range is 600 fC, with 200 fC carried as an alternative.
2. The shaper model is used, and there is no pulser calibration.
3. The pedestal is the `.prg` pedestal.
4. The pickup equals the mean over `resistdrop270–300` in every sub-run. This is uncertain by 0.4–1.1 fC per
   channel in A and 5–10 fC in D.
5. All signal at 225–265 V is treated as pickup.
6. The beam class comes from the matched intensity log.
7. The flash illumination is the same in every sub-run, apart from the beam class.
8. The 85 % imaging fraction and the 50/50 split come from
   `ntof_processing/mm_flash/HANDOFF_CHARGE_COMPARISON_2026-08-11.md`.
9. The Garfield gain curve (no Penning transfer) is used only for its shape.

## What this does not establish

- Q1, and the absolute gain of any chamber.
- Anything about B and C beyond "railed by pickup".
- A usable profile, gain curve or time profile for D.
- The charge scale to better than ±20 % (possibly a factor 2), and whether the range is 600 or 200 fC.
- The origin of the 10 % fluctuation in A.
- The origin of A's +x edge excess.
- Whether the pickup at full gain equals the pickup at low voltage.

Main figures: `gain_curve_A.png`, `profile_AD_ded.png`, `timeprofile_A.png`, `null_vs_lowV.png`, `fluct_A_D.png`,
`lowv_vs_null_ded.png`, `railtime_profile_800_resistdrop0.png`, `look_run_6_feu{1,3,5,7}.png`.
