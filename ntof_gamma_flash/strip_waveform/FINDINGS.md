# The γ-flash pulse on one bare Micromegas strip: findings

Date: 2026-12-03. The strip is MMA, strip 32 of chamber A's Y view. It is digitised at 1 GS/s into 50 Ω.
The main run is 224709 (August, ³He capsule in the beam, 25 HV plateaus). The July runs 224302 and 224327 have the
beam on and no target. The July run 224325 has the beam off and is the null.

Code is in this directory. Small tables are in `results/`. Figures are in
`/media/ucla/work/nTof_x17/gamma_flash/out/strip_waveform/` (called `FIG/` below). Downloads and caches are in
`/media/ucla/work/nTof_x17/gamma_flash/mm/`.

| Script | What it does |
|---|---|
| `common.py` | Calibration, plateaus, the August data loader `Aug`, neutron time-of-flight helpers |
| `t01_timing.py` | Leading edges of the strip and the scintillators against PKUP, and the high-statistics strip onset → `results/timing_224709.json` |
| `t02a_response.py` | Single-deposit response h(t) from isolated pulses → `results/response_h.{json,npz}` |
| `shape_model.py`, `t02_shape_fit.py`, `t02b_plots.py` | Forward model and simultaneous fit of the mean pulses → `results/shape_fit_<variant>.json` |
| `t03_fluct.py`, `t03b_fluct_summary.py` | Campbell analysis → `results/fluct_224709.json`, `results/fluct_summary.json` |
| `extract_july.py`, `t04_july.py` | July extraction and comparison with August → `results/july.json` |
| `t05_hits.py` | Individual pulses after the flash → `results/hits.json` |

Calibration. In 224709 one ADC count is 76.96 µV, so one count·ns is 1.539 fC into 50 Ω. In July one count is
7.69 µV. All charges below are the charge delivered into 50 Ω, in pC. Time zero is the peak of the bunch's PKUP
signal unless stated. Two intensity classes are separated on the PKUP amplitude. The dedicated bunches ("ded") have a
median PKUP twice that of the parasitic bunches ("par"), with a ratio of 2.00.

---

## 1. Absolute timing: the first charge is prompt

We compare the start of the strip pulse with the start of the γ flash in the scintillators. All channels are timed
against the same PKUP peak in the same bunch. The PKUP times agree between the two data products for all 16 common
bunches.

The scintillator 2 % edges (16 bunches, `results/timing_224709.json`, figure `FIG/timing_leading_edge.png`) are
these.

| Channel | 2 % edge (ns after PKUP) |
|---|---|
| Walls (4) | −1742 … −1737 |
| Liquids A, B | −1739 |
| Liquids C, D | −1732 … −1729 |
| Plastics (PSS A–D) | −1711 … −1703 |

The strip onset is measured on the high-statistics mean pulse (`t01_timing.py`, key `strip_high_stat`). We average
all 2184 good bunches, each aligned on its own PKUP peak. We remove a linear baseline fitted on [−2500, −1850] ns and
smooth with a 5-ns boxcar. The onset is the first sample of the last run above 3σ of the baseline noise before the
30 % crossing. The uncertainty is a bootstrap over bunches. A threshold of 2σ or 5σ instead of 3σ moves the onset
by at most 2 ns for all drifts together.

| Drift | Bunches | Onset (ns after PKUP) |
|---|---|---|
| 700 V | 1301 | −1723 ± 2 |
| 600 V | 426 | −1709 ± 4 (−1716 … −1707 for 2σ … 5σ) |
| 500 V | 457 | −1724 ± 3 |
| all | 2184 | −1724 ± 2 |

The 600 V set has the fewest bunches and the highest noise, and its onset depends on the threshold. We therefore
quote −1724 ± 2 ns (all drifts) as the strip onset. An earlier ad hoc average gave −1728 ± 5 ns, which agrees.

The strip therefore starts 11 ns after the liquids' 2 % edge and 18 ns after the walls' 2 % edge. We have no cable map
for these channels. Ten metres of cable difference would shift the comparison by 50 ns, so we take ±50 ns as the
honest cable range. The scintillator signals are also delayed by the photomultiplier transit time, which is
typically 20 to 50 ns. The strip signal is therefore between about 20 ns before and 110 ns after the γ flash reaches
the detector. The first charge is prompt. It does not start hundreds of ns late.

### 1.1 A cable-free number: the delay from the first charge to the bulk rise

The delay between the strip's own first charge and its bulk rise uses only the strip, so it does not depend on any
cable or on the PKUP. The bulk rise is the time at which the mean pulse first reaches 50 % of its early plateau. The
early plateau is the maximum of a 50-ns boxcar in the 500 ns after the onset. The uncertainty is the bootstrap
(statistical), then the change for an onset threshold of 2σ to 5σ (systematic).

| Drift | Onset → 50 % of the early plateau (ns) |
|---|---|
| 700 V | 110 ± 4 (stat) ± 1 (thr) |
| 600 V | 101 ± 5 (stat) +7/−2 (thr) |
| 500 V | 108 ± 4 (stat) ± 1 (thr) |
| all | 110 ± 2.5 (stat) ± 2 (thr) |

The delay is the same at the three drift voltages within the errors. The half-rise times themselves are −1613, −1608
and −1616 ns after PKUP. So the bulk of the charge arrives about 110 ns after the first charge, whatever the drift
field. The single-deposit response rises in 13 ns (section 2.1), so this delay is not an electronics effect. It
measures when the charge is deposited. A delay of 110 ns after the γ flash corresponds to neutrons of about 70 MeV
deposited on arrival (87 ns at 100 MeV, 255 ns at 20 MeV, for 19.5 m).

Three further facts support the prompt start. First, the leading edge is the same at drift 700, 600 and 500 V, so the
first charge does not need to drift. Second, the bulk of the pulse rises later than the first charge, by the 110 ns
above, and the 10–90 % rise takes about 100 ns. Third, the single-deposit response is fast (section 2), so the slow
rise is a property of when the charge is deposited, which the shape fit quantifies.

## 2. Forward model of the pulse shape

### 2.1 The single-deposit response

We find isolated pulses 1.6–16 µs after the flash and average them (293 pulses, `t02a_response.py`, figure
`FIG/response_h.png`). The response has a FWHM of 30–31 ns, a 10–90 % rise of 13 ns and an area of 35 ns times the
peak. The width is the same at low and high resist voltage. There are small bumps of about +0.8 % at +130 and
+220 ns and a dip to −1.3 % at 250–290 ns. The level between 300 and 1500 ns is consistent with zero within ±0.005 of
the peak. This bound is not tight in charge. Integrated over 1.2 µs, ±0.005 of the peak is ±17 % of the pulse area.
We therefore cannot exclude from h(t) alone an ion tail that carries up to ~17 % of the charge in 0.3–1.5 µs.

### 2.2 The model

The model is the one in the brief. The deposition-time profile D(t) is free in 28 bins (5 ns to 4 µs wide) starting
60 ns before the scintillator onset T_REF = −1740 ns. D(t) is convolved with a drift-time box of length T(V_drift)
that has a smeared end. The depth profile ρ(z) is either uniform or free in four depth bins. A charge-dependent gain
sag divides the current by (1 + κF), where F is the fraction of the pulse already landed. Then the result is
convolved with h(t) and passed through a first-order AC coupling with time constant τ_AC. The sag coefficient is
κ = k·A_w + k_s·A, where A is the sag-free charge of the plateau. The first term is the mean-field sag from the
landed charge. The second term is a sag that does not depend on the bunch intensity. The amplitude A_w of a bunch
class scales as (PKUP/PKUP_ref)^γ.

We fit all 25 plateaus × 2 classes at once (50 waveforms, about 27 300 bins). We also fit only the 9 low-gain
plateaus (resist ≤ 530 V, 18 waveforms), where the sag is small. Statistical errors from the fit covariance are
tiny (±1 ns on T). The spread between model variants is much larger, so we quote the spread as the uncertainty.

| Variant | Plateaus | χ²/ndf | T 700/600/500 V (ns) | k (10⁻³/pC) | k_s (10⁻³/pC) | γ |
|---|---|---|---|---|---|---|
| uniform (γ = 1, no k_s) | all | 2.21 | 793 / 866 / 976 | 1.05 | 0 | 1 |
| uniform_self | all | 1.87 | 788 / 866 / 976 | 0.55 | 0.73 | 1 |
| uniform_gamma | all | 1.84 | 789 / 866 / 974 | 1.18 | 0 | 1.28 |
| uniform_self_gamma | all | 1.75 | 787 / 866 / 975 | 0.90 | 0.36 | 1.19 |
| rho4_self_gamma | all | 1.73 | 789 / 867 / 973 | 0.92 | 0.38 | 1.19 |
| dsplit_self_gamma | all | 1.67 | 779 / 876 / 1001 | 0.87 | 0.35 | 1.19 |
| uniform_gamma | ≤ 530 V | 1.34 | 773 / 846 / 983 | 0.97 | 0 | 1.20 |
| rho4_gamma | ≤ 530 V | 1.29 | 774 / 849 / 982 | 1.46 | 0 | 1.25 |
| dsplit_gamma | ≤ 530 V | 1.24 | 769 / 884 / 1026 | 0.90 | 0 | 1.19 |
| rho4_nosag_gamma | ≤ 530 V | 1.45 | 771 / 837 / 968 | 0 | 0 | 1.08 |

**The model does not fit the data within the errors.** The best χ²/ndf is 1.67 on all plateaus and 1.24 on the
low-gain plateaus. The residuals are in `FIG/shape_fit_rho4_self_gamma_residuals.png` and the data against the model
in `FIG/shape_fit_rho4_self_gamma_waveforms.png` (also `FIG/shape_fit_uniform_gamma_max530_waveforms.png`). The misfit
has three parts.

1. The early peak in the first 300 ns is underestimated. At resist 540–550 V the excess reaches 30 % of the
   pulse's charge per µs. The model's single D(t) cannot make the early peak grow with gain as fast as the data do.
2. The data lie above the model by a few per mil of the charge per ns over the whole body of the pulse and the
   first µs of the tail. The mean pull is +0.5 to +1.5 at high gain.
3. At 700/500 V the dedicated pulse rises linearly through the drift box, from 4 to 8 mV. The fitted box is flat.
   Neither ρ(z) nor the sag, which are shared by all plateaus, reproduces this plateau-specific shape.

We did not tune the model further. The numbers below are those of the fits above, and their spread is a lower bound
on the model uncertainty.

### 2.3 Drift time and drift velocity

The end of the drift box is well defined by the falling edge, which moves later by 130–200 ns when the drift
voltage drops from 700 to 500 V. The fitted drift time over all variants is this.

| Drift voltage | T (ns) | v for a 30 mm gap (µm/ns) | Magboltz Ar/iso 90/10 (µm/ns) |
|---|---|---|---|
| 700 V | 780 ± 10 | 38.5 ± 0.5 | 42.6 |
| 600 V | 862 ± 25 | 34.8 ± 1.0 | 40.5 |
| 500 V | 990 ± 35 | 30.3 ± 1.1 | 37.3 |

The velocity uses a 30 mm gap. Chamber A's audited gaps range from 28.3 to 31.1 mm, which adds ±5 % to v. At 700 V
the result agrees with chamber A's timing velocity of 40.0 µm/ns around 9 August within the gap uncertainty. At
500 V it is 19 % below Magboltz. The ratio T(500)/T(700) is 1.27, against 1.14 for Magboltz. We cannot tell whether
this comes from the field near the edge of the drift volume, from space charge left in the gap by the flash, or from
the fit's degeneracy between D(t) and T. The smeared box end is σ = 0.5–6 % of T.

### 2.4 Gain sag

Two direct observations come before any fit. The early fraction (charge in the first 300 ns over the pulse charge)
rises from 0.09–0.11 at resist 500–510 V to 0.25 at 565–570 V, in both classes. The dedicated-to-parasitic charge
ratio falls from 2.0–2.2 at low gain to 1.4–1.5 at 565–570 V. The pulse therefore droops with charge, and the droop
depends mostly on the gain, not much on the bunch intensity.

The fit expresses this with k and k_s. The prediction from c′ = 0.50 µF/m² and a 22 V e-fold is
k_pred = 6.9 × 10⁻⁴ per pC. It uses a collection band of 0.778 mm × 398.58 mm = 3.10 cm² from
`board_accounting.py`, an image fraction of 0.85 and a view split of ½. The brief quotes a band of
1.56 mm × 362 mm (5.65 cm²), which would give k_pred = 3.8 × 10⁻⁴ per pC. This discrepancy is not resolved.

- The mean-field k ranges from 0.55 to 1.46 × 10⁻³ per pC over the variants. This is 0.8 to 2.1 times the repo
  prediction, or 1.4 to 3.8 times the prediction with the brief's band. Written as an e-fold voltage, it is
  V_e ≈ 10–28 V instead of 22 V.
- k, k_s and γ are degenerate. When k_s is free, k drops and k_s takes up the difference. The sum k + k_s is stable
  at 1.25–1.28 × 10⁻³ per pC in the "self" variants, about 1.85 times the repo prediction.
- An intensity-independent sag term lowers χ²/ndf from 1.84 to 1.75 (with γ) and from 2.21 to 1.87 (without γ).
- The fit wants γ = 1.19–1.28. This means the sag-free charge grows faster than the PKUP amplitude. It reflects the
  fact that at low gain, where the sag is small, the ded/par charge ratio is 2.0–2.2, above the PKUP ratio of 2.00.
  We cannot tell whether this is a PKUP non-linearity, a difference between the two bunch types, or a sag the model
  misses.
- The sag-free amplitude grows with the resist voltage with an e-fold of 17.2 V at drift 700 V and 12.3–12.6 V at
  600 and 500 V (`FIG/shape_fit_<variant>_amplitudes.png`).
- τ_AC = 104–113 µs. After the flash the baseline sits below zero by about −7.5 × 10⁻³ of the pulse charge per µs
  from 16 to 30 µs, which is the AC return.

### 2.5 The deposition-time profile D(t)

D(t) is measured from the scintillator onset T_REF. Figure `FIG/shape_fit_rho4_self_gamma_D.png`.

| Window after T_REF | Fraction of the charge (range over variants) | Neutron energy if deposited on arrival |
|---|---|---|
| −60 to 50 ns ("prompt") | 0.002–0.007 | γ flash, or neutrons above ~150 MeV |
| 50–400 ns | 0.70–0.75 (0.59 with no sag) | above ~10 MeV |
| 0.4–1.5 µs | 0.12–0.18 | ~1–10 MeV |
| 1.5–18 µs | 0.10–0.12 (0.17 in one dsplit set; 0.29 with no sag) | below ~1 MeV |

The bulk of the charge is deposited 50 to 400 ns after the flash, with the maximum in the 100–200 ns bins. This
agrees with the cable-free 110 ns delay of section 1.1. Less than 1 % arrives within 50 ns of the flash. Individual
D bins jump between neighbours, because the free bins are anticorrelated. Only the window sums above are meaningful.
We did not run the bunch bootstrap (`--boot`). The bins' covariance errors are small, so the variant spread is the
uncertainty we quote.

### 2.6 Degeneracies

- **Depth profile.** With four free depth bins, ρ goes from 0.90 near the mesh to 1.12 near the cathode, both on all
  plateaus and on the low-gain plateaus. ρ is uniform within about ±10 %. Allowing ρ to vary changes χ²/ndf by less
  than 0.05 and leaves the D fractions unchanged.
- **Late deposition against long drift in the fringe field.** If the tail came from charge drifting slowly in a weak
  field, it would scale with 1/v. In the dsplit fits D is free per drift voltage. The tail above 1.5 µs is 0.107,
  0.117 and 0.117 of the charge at 700, 600 and 500 V (all plateaus). It does not scale with the drift velocity.
  The 0.4–1.5 µs fraction moves (0.18, 0.14, 0.13), but this window overlaps the box end and is degenerate with T.
- **Ion tail against late charge.** Section 5 shows that discrete pulses at 1.6–4 µs carry 30–75 % of the charge
  that D(t) puts there. So at least that part of the tail is real late charge, not an ion tail. h(t) alone cannot
  exclude an ion tail of up to ~17 % in 0.3–1.5 µs.
- **Tail against gain and intensity.** The charge in [0.5, 3] µs after PKUP is 3–5 % of the pulse charge at
  565–570 V and 4–9 % at 500–530 V, in both classes (`results/july.json`). The tail is relatively larger at low gain,
  which the sag explains, since the sag suppresses late charge most at high gain. The tail does not depend on the
  intensity class beyond the scatter.
- **Sag against γ and k_s.** These are degenerate (section 2.4).

## 3. Campbell granularity

For a sum of independent deposits, the variance of the bunch charge is N⟨q²⟩ and the mean is N⟨q⟩. The effective
deposit is q_eff = var/mean = ⟨q²⟩/⟨q⟩, and N_eff = mean²/var. We use the pulse window from −1760 to −260 ns. From
the variance we remove the part correlated with the PKUP amplitude and a linear trend in wall time. We subtract the
electronic noise measured in the same window 8 µs earlier. Results per plateau are in `results/fluct_224709.json`
and the summary in `results/fluct_summary.json`. Figures are `FIG/fluct_qeff.png` and `FIG/fluct_time_resolved.png`.

- **Noise and jitter are small.** The noise variance is 15–42 pC², against a signal variance of 150–130 000 pC². The
  PKUP regression removes less than 10 % of the variance.
- **The deposits are independent.** If the variance came from independent deposits, q_eff would be the same in both
  classes. If it came from a common-mode fluctuation, var/mean² would be the same in both classes. The geometric mean
  over the nine low-gain plateaus is q_eff(ded)/q_eff(par) = 0.90 ×/÷ 1.16, while
  (1/N_eff)(ded)/(1/N_eff)(par) = 0.43 ×/÷ 1.15. The mean charge ratio is 2.08. Over all 25 plateaus the ratios are
  0.93 and 0.50. The variance is therefore proportional to the mean. Common mode is excluded.
- **Deposit size.** At low gain (resist ≤ 530 V), one effective deposit is 2.4 ± 0.2 % of a dedicated pulse
  (N_eff = 43 ± 3) and 6.0 ± 0.9 % of a parasitic pulse (N_eff = 20 ± 3). With the first-order sag correction it is
  4.1 ± 0.5 % of a dedicated pulse. The sag correction uses κ from the fit, and its size depends on the variant. At
  high gain (≥ 555 V) the uncorrected value is 1.7 ± 0.2 %.
- **Stationarity.** The two halves of each plateau give q_eff values that agree within a factor of about 1.5 at low
  gain and within a factor of 2–3 at high gain. The high-gain values are dominated by a few very large deposits, so
  they are not stable.
- **Time-resolved.** In 100-ns slices, at low gain, var/mean of the first 300 ns is 2.2 times q_eff of the whole
  pulse (median). In 300–900 ns it is 0.9 times and in 900–1500 ns it is 0.6 times. In the tail windows (1.5–5 µs)
  it is 1.1–1.8 times. The early deposits are therefore larger than the late ones. The interquartile ranges are
  wide (for example 6–21 pC early against 2–7 pC late). The correlation between the first 500 ns and the rest of the
  pulse is 0.01 (IQR −0.11 to 0.05). The early and late charges are independent, as expected for separate deposits.
- **Primary electrons.** One deposit corresponds to n_e = q_eff / (G · e · 0.425) = q_eff[pC] × 1.47 × 10⁷ / G
  primary electrons. At 700/500–505 V, q_eff = 2.4 pC. This gives 3.5 × 10⁴ primary electrons for G = 10³ and
  1.2 × 10⁴ for G = 3 × 10³. At 700/530 V, q_eff = 11.4 pC, which gives 1.7 × 10⁵ and 5.6 × 10⁴. We do not know the
  gain at these voltages. With 26 eV per pair in argon, 3.5 × 10⁴ electrons is about 0.9 MeV deposited in the gas,
  and 1.2 × 10⁴ electrons is about 0.3 MeV. q_eff grows with the gain more slowly than the sag-free amplitude does,
  so the conversion is not consistent across plateaus at one fixed gain.

## 4. July runs against August

Figures `FIG/july_shapes.png` and `FIG/july_vs_august_metrics.png`, table `results/july.json`. We do not know which
chamber or strip the July channels are. The HV state is labelled by chamber A's setpoints, since the July ladders
moved all four chambers together. 224302 has HV records only for part of the run.

- **Null.** In 224325 (beam off, 5277 bunches) the mean charge in the flash window is −0.03 pC and the signal
  variance is 0.01 pC² after the noise subtraction. The null is consistent with zero for every statistic.
- **Timing.** The PKUP peak is at the same block sample (13341) in July and August. The July onsets of the mean pulse
  (per HV group, 3σ estimator) are −1702 to −1675 ns (224302) and −1688 to −1613 ns (224327). The 10 % edges are
  −1597 to −1569 ns and −1641 to −1573 ns, against −1690 to −1607 ns in August with the same estimator. The July
  pulses rise 20–60 ns later. This is within the ±50 ns cable range, and the July channels may be cabled differently.
  Timing agrees within that range.
- **Shape, 224302 (MMB, Ar/CF₄/iso 88/10/2, drift 800 V).** The pulse is a box with a 50 % fall at −1050 to −890 ns,
  so the box is about 650 ns long. This is shorter than in August, as expected for the faster CF₄ mixture. The early
  fraction is 0.11–0.15 (ded) and 0.06–0.08 (par). The window after 0.5 µs is negative (−5 to −6 % of the charge),
  while in August it is +3 to +9 %. So either the late charge is absent in 224302 or the AC undershoot is larger.
  The granularity is the same as in August (1/N_eff = 0.016–0.04 ded, 0.03–0.04 par).
- **Shape, 224327 (MMA, Ar/iso 95/5, drift 600 and 800 V, resist 465–480 V).** The pulses are small (33–640 pC) and
  lumpy. 1/N_eff is 0.2–0.9 at drift 600 V, so a pulse is made of only 1 to 5 effective deposits. At 800/480 V it is
  0.06–0.09. The mean shapes show a second bump around −450 ns that is not stable between groups. With so few
  deposits per bunch, the mean shape is not determined well enough to compare with August.
- The flash pulse exists without a target in both July runs. Its size cannot be compared with August because the
  gas, the chamber and the gain are different.

## 5. Individual pulses after the flash

### 5.1 Inside the 30-µs block, 1.6–16 µs after the flash

We subtract the smoothed mean trace of each plateau and class from each bunch and find pulses above 8 mV. We find
3606 pulses (figure `FIG/hits_in_block.png`). The time t after the flash gives the neutron energy
E = (72.3 · 19.5 / t_flight[µs])² eV, with t_flight = t + 65 ns. The drift time blurs this by up to T ≈ 0.8–1 µs. At
1.6 µs the energy is about 700 keV (up to 1.4 MeV after the drift correction). At 16 µs it is about 7 keV.

- The rate falls steeply, roughly as t^−3.6. At 1.6–2 µs it is 0.27, 1.1 and 2.0 pulses per bunch per µs for resist
  500–530, 535–550 and 555–570 V. The rate rises with gain, so it is threshold-limited.
- The charge of these pulses as a fraction of the sag-free flash charge A is 0.02–0.05 per µs at 1.6–2 µs. D(t)
  from the fit gives 0.069 per µs in the same window. The discrete pulses therefore carry 30–75 % of the late charge
  in the fit. Between 1.5 and 4 µs the pulses carry 0.03 of A, and D(t) puts 0.085 of A there.
- The median pulse is 23–29 pC at every gain. This is set by the threshold. As a fraction of A it is 5.9 % at
  500–530 V and 0.5 % at 555–570 V.

### 5.2 Zero-suppressed blocks, 30 µs to 20 ms

August has only block summaries (time, peak, integral). July has the waveforms. Figure `FIG/hits_zs_rate.png`.
Here 30 µs corresponds to 2.2 keV, 1 ms to 2 eV and 8.9 ms to 25 meV.

| Time after PKUP | 224709, 500–530 V | 224709, 555–570 V | 224327 (> 4 mV) | 224325 beam off |
|---|---|---|---|---|
| 30–50 µs | 0.32 | 5.6 | 0.62 | 0 |
| 0.1–0.2 ms | 0.06 | 1.2 | 0.13 | 0.008 |
| 0.5–1 ms | 0.008 | 0.12 | 0.023 | 0.0015 |
| 5–10 ms | 0.0008 | 0.095 | 0.008 | 0.003 |
| 10–20 ms | 0.0004 | 0.034 | 0.002 | 0.003 |

Rates are per bunch per ms. In August the rate falls until about 1 ms and then rises again at 5–10 ms at high gain.
This bump sits at the thermal-neutron time (8.9 ms for 25 meV). It is absent in 224327, which had no target. In
224325 the beam-off rate is about 0.003 per bunch per ms, which is the floor to subtract. In 224302 (MMB) the rate
rises at 2–20 ms to 0.2–0.4 per bunch per ms and the amplitudes are much larger (99th percentile 33 mV against
1.7 mV in 224327). We cannot tell what this is.

These pulses come from neutrons below 2.2 keV. Such neutrons cannot give MeV recoils, so the pulses are capture
products, γ-induced electrons or other heavily ionising products. The data do not tell which.

### 5.3 Extrapolation into the first 4 µs

This cannot be done from the pulses alone. A power law fitted at 1.6–16 µs (index −3.6) integrates to 2.9 times A
between 0.26 and 4 µs. That is more than the whole pulse charge, so a single power law cannot be extended into the
flash. Below about 1.5 µs the pulses pile up (at 1 µs the extrapolated rate is above 10 per µs, with a 30-ns response
on top of the flash continuum). Their charge is also reduced by the sag from the flash charge, which the pulses
themselves cannot measure. The only estimate of the charge in the first 4 µs is D(t) from the shape fit (section 2.5),
with its model uncertainty. The pulses check D(t) only from 1.6 µs on, where they account for 30–75 % of it.

## Assumptions

- The PKUP peak is a stable time reference within a bunch. The ded/par split uses the PKUP amplitude only.
- Plateaus are from `hv_plateaus_224709.csv` with a 45 s settling cut.
- The drift gap is 30 mm for the velocity, ±5 %.
- Cable delays are unknown. We assume ±50 ns between any two channels and 20–50 ns photomultiplier transit time.
- Image fraction 0.85 × ½ and c′ = 0.50 µF/m², as in the brief. The collection band is the repo value (3.10 cm²).
- The neutron energy uses L = 19.5 m and ignores the drift time unless stated.

## What this does not establish

- The shape model does not fit (χ²/ndf ≥ 1.24). The D(t) fractions, T and k carry a model uncertainty that the
  variant spread only bounds from below.
- The gain is not known, so the deposit size in primary electrons is known only up to G.
- The low drift velocity at 500 V (19 % below Magboltz) is not explained.
- γ > 1 (sag-free charge growing faster than PKUP) is not explained.
- The collection band in the brief and in `board_accounting.py` differ by a factor 1.8. The sag comparison depends on
  which is right.
- The July chambers and strips are not identified, and July used different gases. A quantitative July/August
  comparison of size and tail is not possible.
- What produces the 30 µs–20 ms pulses, and the late-time rise in 224302, is not established.
- An ion tail of up to ~17 % of the charge in 0.3–1.5 µs is not excluded.

## Housekeeping

The July raw files (24 GB) are in `/media/ucla/work/nTof_x17/gamma_flash/mm/raw_2026-07/`. They are also on EOS and
the extraction is done (`mm/july/mm_<run>.npz`), so they can be deleted when this study is closed.

## Production insulator (2026-12-14)

The sag prediction of section 2.4 is k_pred = 1/(0.425 A_band c′ V_e). With the production c′ = 0.644 µF/m² (shipped 0.4985, ratio
1.29, bracket 1.19 to 1.53) and the repo band of 3.10 cm², k_pred is 5.4 × 10⁻⁴ per pC (4.5 to 5.8), against 6.9 × 10⁻⁴. The
mean-field k of the fits (0.55 to 1.46 × 10⁻³) is then 1.0 to 2.7 times the prediction (0.8 to 2.1 before), and k + k_s
(1.27 × 10⁻³) is 2.4 times (1.8 before). With the band of the brief (5.65 cm²) the prediction is 2.9 × 10⁻⁴ (3.8 × 10⁻⁴ before).
The sheet c′ that the fitted k alone would need is 0.24 to 0.63 µF/m² for the band of 3.10 cm². The shipped c′ lies inside this range
and the production c′ is just above its top. The mechanism has the right size within a factor 2 to 3. The unresolved collection band is a larger
uncertainty than the insulator. The fitted values themselves, and the sag-corrected fractions of section 2.5, do not involve
c′. The image fraction 0.85 is a named input that will move by a few per cent with the new kernels.
