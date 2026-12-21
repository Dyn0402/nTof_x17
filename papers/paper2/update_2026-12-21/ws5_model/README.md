# WS5 of the Paper II update: σ0, the model description and the two papers

2026-12-21. Brief: `papers/paper2/PLAN_2026-12-21.md` § WS5 (Dylan's decisions D5 and D6), audit
`papers/paper2/AUDIT_2026-12-21.md` (D5, D6, R7, R8), findings `papers/paper2/audit_2026-12-21/kernel_calib/findings.md`
and `crosspaper/findings.md`. No paper prose was edited. The replacement text below is a proposal for the WS6 text
agents and for Dylan.

Every number on this page is in `results.json`, with its source. `collect_results.py` rebuilds that file from the
sources. Large inputs and outputs are in `$WORK_DATA/paper2_update/ws5/` (desktop, scratch).

## The answers

1. **σ0.** We recommend keeping σ0 = 0.30 mm as the constant of the model, with no reprocessing. The paper should say
   that σ0 is defined only together with t0, and should quote the measured range instead of an uncertainty. On the
   bench, with t0 fixed by the trigger, the five chambers give 0.17 to 0.32 mm. In the beam, with t0 at the start of
   the charge column, chamber E gives 0.35 mm. The physical origin is not the avalanche or the induction. On X it is
   the image of the resistive strips on the two pad columns under each strip (0.26 to 0.34 mm). On Y it is the spread
   along the resistive strip during the first sample (0.16 to 0.29 mm).
2. **k_w.** The range is 0.93 to 1.08, in both directions, not 1.00 to 1.08. Most of k_w is the error of the gap that
   the timing velocity was computed with. `docs/PARAMETERS.md` is corrected.
3. **Sheet resistance.** The `\askStephan` box can be replaced by two sentences that convert D_RC to 2.0 to
   6.3 MΩ/□ and quote Paper I's per-chamber values. Ledger lines 204 and 231 are corrected to the decision of
   2026-12-18.
4. **R8.** The model reproduces the first-neighbour fraction in both views. It gives only about two thirds of the
   measured second neighbour. The sentence "the fractions of §2 are what the model produces" must be softened.
5. **R7.** On the pass-1 model of chamber A, with t0 pinned, the cost of the X asymmetry is −0.07 or +0.09° on the
   mean angle, ∓0.23° at normal incidence, and +0.01° on the resolution.
6. **Coupling.** The direct capacitive pulse is about 3 % (2.9 to 3.2 %) with the strips as built. The far-side
   floor is 6 to 7 % (X) and about 10 % (Y), and has no calculated origin. The coupling report quoted the old 2 to
   2.5 %, so it was rebuilt from its generator.

## 1. σ0: what it is and what to quote (D5)

**What was measured before.** The study of 12-17 (`rerun/model_audit/followups/fc_sigma0_trade/REPORT.md`, section
"Resolution") showed that σ0 cannot be separated from t0 on tracks at normal incidence. An earlier t0 gives the charge
more drift time and therefore more diffusion, so the fit then needs a smaller σ0. For this reason σ0 has a meaning
only at a stated t0. We re-read its two measurements from `results/fc_headon_t0scan.json`.

| where | t0 | σ0 (one value, both views) |
|---|---|---|
| bench, chamber A | pinned at the trigger latency | 0.275 ± 0.007 mm |
| bench, chamber B | same | 0.218 ± 0.013 mm |
| bench, chamber C | same | 0.171 ± 0.030 mm (49 X planes) |
| bench, chamber D | same | 0.324 ± 0.018 mm (29 X planes) |
| bench, chamber E | same | 0.316 ± 0.008 mm |
| beam, chamber E, run 71 | at the start of the charge column | 0.348 to 0.362 mm over three fields (0.35 ± 0.01) |
| beam, chamber E | LM fit, t0 free within ±180 ns | 0.31 to 0.34 mm |
| beam, chamber E | Nelder–Mead fit (October) | 0.28 to 0.30 mm |

The bench values have a mean of 0.26 mm and a spread of 0.07 mm (rms). This spread is larger than their statistical
errors, and we cannot explain it.

**What it costs.** We read the cost from the bench arms of the same study (`results/fc_trade.json`, map applied, σ0
fixed at 0.24 and at 0.31 mm). Moving σ0 from 0.24 to 0.31 mm changes the angle scale by 0.5 to 2.5 % (chamber E X
the largest). It changes the angle resolution by 0.00 to 0.08° (again chamber E X). The calibration of k_w absorbs the
scale, because w0 and k_w were measured with the same σ0. So the bench angles are consistent as produced.

**Recommendation.** Keep 0.30 mm in every bundle. It lies inside the measured range and no product has to be redone.
Quote it as "0.30 mm, inside the measured range 0.17 to 0.35 mm", not as "0.30 ± 0.05 mm". The ±0.05 mm of the 12-17
proposal covers the bench mean and the beam value, but it does not cover chambers B and C (0.22 and 0.17 mm). An
uncertainty would also suggest a measurement error, while the range is a property of the t0 convention and of the
chambers.

**The physical origin.** The avalanche and the static induction through the 53 µm insulator are much narrower than a
strip: about 0.025 mm and 0.05 mm (`fc_sigma0_trade/results/stackup_induction.json`, 50 µm case). They cannot give
0.3 mm. Two other effects can, one per view.

- **X view (across the resistive strips).** The resistive strips are 486 µm wide on the 780 µm pad pitch, with the
  gaps over the pad centres (ledger §2). Every resistive strip therefore lies over the border between two pad columns.
  The charge that lands on a strip is seen by both columns at once, with the same sign. The calculation of the induced
  signals for the board as built (`papers/paper2/hits_daq/results/coupling_imaging_kernel.json`, no smear, charge over
  a gap stays where it lands) gives a footprint equivalent to a Gaussian of 0.26 mm (no ions), 0.27 mm (ion fraction
  0.2) and 0.34 mm (ion fraction 0.91). If the charge over a gap moves to the nearer strip, the width is 0.32 to
  0.44 mm. With the strips centred on the pads it would be 0.06 mm. So the registration of the resistive strips can
  supply the whole σ0 on X.
- **Y view (along the resistive strips).** Here the strips give no such box. The charge spreads along the strip from
  the moment it lands. During the first 60 ns sample this spread reaches σ = √(2 D_RC · 60 ns), which is 0.21 (A), 0.25
  (B), 0.23 (C), 0.29 (D) and 0.16 mm (E) with the pass-1 D_RC. The model also applies the RC spread from the moment of
  landing, so on Y σ0 and D_RC share the early part of the spread. We have no measurement of how they divide it.

**The fitter.** The fit of (p0, w, t0) is a variable-projection Levenberg–Marquardt fit (`wft/model.py`, `FITTER =
'lm'` since commit 3597bcc9 of 2026-10-28), with the charges solved by non-negative least squares inside it. t0 is kept
within ±180 ns of its starting value (`LM_T0_RANGE`). On the bench t0 is pinned at the trigger latency (prior σ
0.05 ns), and the guard does nothing. In the beam t0 is free, and on 34 to 57 % of the head-on planes it is the
±180 ns guard that decides t0. Pass 1 (bench and SPS) ran with this fitter.

### Proposed text, the same physics in both papers

**Paper II, `papers/paper2/sections/02_signal_formation.tex:5-8`.** Replace "Three things put the charge ... same for
every depth." with:

> Three things put the charge of one depth on more than one strip. The diffusion during the drift grows as
> $\sqrt{u}$. The charge also reaches the readout with a prompt footprint, which is the same for every depth. The
> avalanche and the induction through the 53\,\textmu m insulator are much narrower than a strip (about 0.03 and
> 0.05\,mm), so they do not set this footprint. Across the resistive strips the footprint comes from the strips
> themselves. Each resistive strip lies over the border between two pad columns, so the charge that lands on it is
> seen by both columns at once. A calculation of the induced signals for the board as built gives a footprint
> equivalent to a Gaussian of 0.26 to 0.34\,mm. Along the resistive strips the footprint is the spreading of the
> charge along the strip during the first sample.

(Then the existing "And the charge deposited on a resistive strip does not stay where it landed ..." continues. The
pad plane has to be introduced before this, which is WS6's job. The imaging calculation has no home in a paper yet:
either a short appendix in Paper II or a citation of the coupling study.)

**Paper II, `papers/paper2/sections/01_introduction.tex:14`.** Replace "the prompt footprint of the avalanche and its
induction" with "the prompt footprint with which the charge reaches the readout".

**Paper II, `papers/paper2/sections/04_forward_model.tex:24-27`.** Replace "For given $(p_0, w, t_0)$ they are solved
... measured from the data." with:

> For given $(p_0, w, t_0)$ they are solved by non-negative least squares. The three geometric parameters are then
> found by a Levenberg--Marquardt minimisation of the $\chi^2$ over every sample of every strip in a window around the
> candidate, with the noise of each strip measured from the data. On the bench $t_0$ is fixed by the trigger
> (\cref{sec:calibration}). In the beam the trigger is not synchronous with the readout clock, so $t_0$ is free within
> 180\,ns of its starting value.

**Paper II, `papers/paper2/sections/04_forward_model.tex:55-56`.** After "so the latency is one number per view." add:
"This holds on the bench. In the beam $t_0$ is a free parameter of the fit."

**Paper II, `papers/paper2/sections/04_forward_model.tex:59-62`.** Replace the first sentence of the item
"Footprint and diffusion" ("$\sigma_0 = 0.30$\,mm ... is not a measurement.") with:

> \emph{Footprint and diffusion.} The prompt footprint $\sigma_0$ is the width of the charge of one depth bin at the
> start of the sample in which it lands. On tracks at normal incidence $\sigma_0$ cannot be separated from the time
> origin. An earlier $t_0$ gives the charge more drift time and therefore more diffusion, so the fit then needs a
> smaller $\sigma_0$. We therefore measure $\sigma_0$ with $t_0$ fixed. On the bench, with $t_0$ fixed by the trigger
> latency, the five chambers give 0.17 to 0.32\,mm, 0.26\,mm on average. In the beam, with $t_0$ at the start of the
> charge column, chamber~E gives 0.35\,mm. We use $\sigma_0 = 0.30$\,mm for all chambers and both views, which lies
> inside this range. Changing $\sigma_0$ from 0.24 to 0.31\,mm on the bench changes the angle scale by 0.5 to 2.5\,\%,
> which $k_w$ absorbs, and the angle resolution by at most 0.08\textdegree{}.

(The $D_p$ sentence stays.)

**Paper II, `papers/paper2/sections/04_forward_model.tex:102-104`.** "the readout constants ($\sigma_0$, the pulse
response, $D_{RC}$) carry from the beam to the bench" is too strong. Proposed: "the readout constants ($\sigma_0$, the
pulse response, $D_{RC}$) agree between the beam and the bench within their spread ($\sigma_0$ 0.35\,mm in the beam
against 0.17 to 0.32\,mm on the bench; $D_{RC}$ of chamber~E $2.2\times10^{-4}$\,mm$^2$/ns in the beam against 2.6 and
$2.8\times10^{-4}$ on the bench~\cite{paperItr})".

**Paper I, `papers/paper1_v5/sections/02_chambers.tex:41-42`** and the same sentence in the technical report,
**`papers/paper1_techreport/sections/T7_further_detail.tex:490-491`.** Replace "that diffusion and the footprint of the
avalanche already cause." with:

> that diffusion and the prompt footprint of the charge already cause. This prompt footprint, about 0.3\,mm, is set by
> the resistive strips and not by the avalanche~\cite{paperII}.

(Both sentences also cite `paperIIb`, a retired name; WS6 should check the key.)

**Paper I, `papers/paper1_v5/sections/03_setup.tex:75`.** Replace "the footprint of the avalanche" with "the prompt
footprint of the charge on the readout". Paper I's line 70 already says that t0 is fixed on the bench and free in the
beam, which agrees with Paper II.

Paper I quotes no value of σ0, so no number changes there.

## 2. k_w and the gaps

**Which gap each velocity uses.** The timing velocity v of each golden row is the input gap divided by the duration of
the charge column (`rerun/calib/physics_inputs.json`). The gap is the timing-free gap, from the extent across the
strips of inclined tracks.

| chamber | input gap (mm) | timing v (µm/ns) | k_w X / Y | mean k_w | Paper I gap v × T (mm) | v × T / input gap | remainder |
|---|---|---|---|---|---|---|---|
| A | 28.08 ± 0.19 | 35.8 | 1.037 / 1.015 | 1.026 | 28.40 | 1.011 | +1.5 % |
| B | 31.12 ± 0.42 | 39.3 | 0.980 / 0.978 | 0.979 | 31.45 | 1.011 | −3.2 % |
| C | 28.0, adopted, no measurement | 24.17 | 1.075 / 1.080 | 1.078 | 29.44 | 1.051 | +2.6 % |
| D | 29.44 ± 1.12 | 36.8 | 1.000 / 1.009 | 1.005 | 29.38 | 0.998 | +0.7 % |
| E | 30.48 ± 0.44 | 33.0 | 0.933 / 0.961 | 0.947 | 29.54 | 0.969 | −2.2 % |

The k_w values are those of the EOS pass-1 golden bundles (`Analysis_pass1/<row>/wft/calib_bundle/w0kw.json`; A and E
re-fetched today and identical to the audit's copies). The v × T gaps are Paper I's
(`rerun/paper1_gap/audit/gaps_all/gaps_summary.csv`, column `stack`).

**What k_w is.** The angle uses k_w · v, which is measured against the reference tracks. Paper I calls this product
the angle-scale velocity, and calls v the timing velocity. Since v = g / T, k_w = (angle-scale velocity × T) / g. This
is the ratio of Paper I's second gap measurement, the angle-scale velocity times the duration of the column, to the
gap that the timing velocity used. The table shows that k_w follows this ratio from chamber to chamber (correlation
0.93 over the five chambers). The rms of k_w − 1 is 4.5 %, and the rms of the remainder is 2.2 %. So most of k_w is
the error of the input gap. The two extreme values belong to the two weakest gaps. Chamber C has no gap measurement and
uses 28 mm, while v × T gives 29.4 mm. Chamber E's bench gap is 30.48 mm, while v × T gives 29.5 mm. A remainder of up
to 3 % (B −3.2 %, C +2.6 %) is not traced. The bench angle does not depend on the gap, since k_w · v is measured
against the reference.

### Proposed text

**Paper II, `papers/paper2/sections/04_forward_model.tex:63-64`.** Replace the item "Drift velocity" with:

> \emph{Drift velocity.} $v$ is the drift gap divided by the duration of the charge column of the fitted tracks, with
> no gas simulation as a prior. Paper~I calls it the timing velocity~\cite{paperI}. The gap is measured without any
> timing, from the extent across the strips of inclined tracks: 28.1 (A), 31.1 (B), 29.4 (D) and 30.5\,mm (E).
> Chamber~C has no such measurement, and we use 28\,mm for it.

**Paper II, `papers/paper2/sections/04_forward_model.tex:69-72`.** Replace "After the last step $k_w$ is 1.00 to 1.08:
... carries the difference." with:

> After the last step $k_w$ is 0.93 to 1.08, in both directions. The product $k_w v$ is the velocity that makes the
> angles agree with the reference, which Paper~I calls the angle-scale velocity~\cite{paperI}. $k_w$ is therefore the
> ratio of the angle-scale velocity to the timing velocity. Most of it is the error of the gap used for the timing
> velocity. Paper~I measures the gap a second way, as the product of the angle-scale velocity and the duration of the
> column. The ratio of that gap to the gap used here is 0.97 to 1.05, and it follows $k_w$ from chamber to chamber.
> The two extreme values of $k_w$, 0.95 on chamber~E and 1.08 on chamber~C, belong to the two chambers whose gap is
> least certain. A remainder of up to 3\,\% is not explained. The angle does not depend on the gap, since $k_w v$ is
> measured against the reference.

(The `\askDylan` on whether k_w transfers to the SPS stays open; it is WS3's known-angle question. Chamber E's k_w
being mostly a gap correction is relevant to it, see `kernel_calib/findings.md` finding 3.)

**Optional, `tab:calib` (`04_forward_model.tex:80-94`).** Add two columns, the input gap and k_w (X/Y), so that the
reader sees the 0.93 to 1.08.

**`docs/PARAMETERS.md` (done).** Line 123: the golden-row k_w is now "0.93–1.08, in both directions" with the ten
values. Line 133: the "method's own angle scale" bullet is replaced by the gap explanation above. Line 70: the σ0 row
now gives its meaning, its origin and its two measurements at a defined t0.

## 3. Sheet resistance (D6)

The conversion is that of the technical report (`papers/paper1_techreport/sections/T2_design_production.tex:306-312`,
`app:rhos`). The spreading constant is D_RC = 1/(ρ_s c′). For the production insulator and the strips as built,
D_RC = 1.39 × 10⁻³ mm²/ns corresponds to 1 MΩ/□ (5 % uncertainty). The pass-1 D_RC of `tab:calib` therefore give
3.6 (A), 2.7 (B), 3.0 (C), 2.0 (D) and 6.3 MΩ/□ (E). These are the "pass 1" column of the technical report's
`tab:rhosfit`. Dylan decided on 12-18 that the papers quote the mean of three readings per chamber: A 4.0 ± 1.0,
B 2.9 ± 0.4, C 2.8 ± 1.0, D 2.3 ± 0.3, E 5.6 ± 0.7 MΩ/□.

In the Y view D_RC trades with D_p. The joint X + Y fit, which takes D_p from the X view, gives D_RC lower by 26 % (A),
18 % (B) and 16 % (D), higher by 18 % (E), and higher by a factor 1.7 on C.

### Proposed text

**Paper II, `papers/paper2/sections/02_signal_formation.tex:28`.** Replace the `\askStephan` box with:

> The spreading constant $D_{RC}$ of \cref{sec:calibration} is set by the sheet resistance $\rho_s$ of the resistive
> strips, $D_{RC} = 1/(\rho_s c')$, where $c'$ is the capacitance per unit area between a resistive strip and the
> pads below it. For the production insulator and the resistive strips as built, $D_{RC} = 1.39\times10^{-3}$\,mm$^2$/ns
> corresponds to 1\,M$\Omega/\square$~\cite{paperItr}. The values of \cref{tab:calib} therefore correspond to 2.0 to
> 6.3\,M$\Omega/\square$. Paper~I quotes the sheet resistance of each chamber as the mean of three readings of the
> charge spread: 4.0 $\pm$ 1.0 (A), 2.9 $\pm$ 0.4 (B), 2.8 $\pm$ 1.0 (C), 2.3 $\pm$ 0.3 (D) and
> 5.6 $\pm$ 0.7\,M$\Omega/\square$ (E)~\cite{paperI,paperItr}. Their mean, 3.5 $\pm$ 0.7\,M$\Omega/\square$, agrees
> with the probe measurement on the boards, 4.0 $\pm$ 0.7\,M$\Omega/\square$.

**Paper II, `papers/paper2/sections/04_forward_model.tex:57-58`** (item "Resistive spreading"). After "the other
constants fixed." add:

> In the Y view the spreading along the resistive strips and the drift diffusion both widen the charge, so this fit
> trades $D_{RC}$ against $D_p$. With $D_p$ taken from the X view instead, $D_{RC}$ changes by 16 to 26\,\% on
> chambers A, B, D and E, and by a factor 1.7 on chamber~C~\cite{paperItr}.

Paper I already quotes chamber A at 4.0 ± 1.0 and the range 2.3 to 5.6 MΩ/□ (`02_chambers.tex:168-179`). Nothing
changes there.

**Ledger (done).** `docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md:231` ("no value chosen") is struck through and
points to the decision of 2026-12-18 (row "Sheet resistance", line 111, commit `e89b480b`). Line 204 (§9, item 6),
which said "Dylan has not chosen a value for the papers", is corrected the same way. Both keep "no single paste value
is decided". No new decision was written.

## 4. R8: does the model produce the neighbour fractions?

**What we did.** `r8_kernel_overlay.py` takes the head-on planes of chamber E in SPS run 71 (RAW, 243 V/cm; the
`ws_sps` cache, 800 planes per view). It applies the estimator of `rerun/paper1_spsfigs/kernel_job.py` to the data:
the lead strip is the brightest live strip with a peak of 400 to 3000 ADC, and each neighbour's amplitude is its
maximum within ±4 samples of the lead's peak. Then it fits each plane with the production fit (LM, t0 free, as the SPS
pass) at the pass-1 constants (σ0 0.30 mm, D_RC 2.2 × 10⁻⁴ mm²/ns) and the Magboltz D_p of the beam gas (0.005). It
builds the model waveforms of the fit and applies the same estimator to them, once without noise and once with each
strip's noise added. Samples the FEU dropped are zero in both. Two more arms use D_p = 0.020 (the bench value, which
the SPS pass rows carry) and σ0 = 0.35 mm.

**What we see.** `figures/r8_overlay.png` shows the neighbour profile of the data and of the model on the same
planes. The table gives the mean ratios (bootstrap errors 0.004 to 0.006).

| view | data: first / lead | model with noise | data: second / first | model with noise | model, noise-free |
|---|---|---|---|---|---|
| X | 0.374 | 0.368 | 0.154 | 0.105 | 0.051 |
| Y | 0.377 | 0.374 | 0.230 | 0.163 | 0.131 |
| X, model D_p 0.020 | | 0.443 | | 0.176 | 0.140 |
| Y, model D_p 0.020 | | 0.464 | | 0.212 | 0.187 |
| X, model σ0 0.35 | | 0.383 | | 0.111 | 0.057 |
| Y, model σ0 0.35 | | 0.397 | | 0.162 | 0.131 |

With the physical constants the model reproduces the first neighbour in both views (0.37 against 0.37 and 0.38).
However, it gives about two thirds of the measured second neighbour (0.68 of it in X, 0.71 in Y). Without noise the X
second neighbour falls to a third of the data. This agrees with the audit's quick toy (≤ 0.05). With the bench
diffusion the model reaches the second neighbour, but then the first neighbour is 0.44 to 0.46, which is too wide. So
no set of the model's constants gives both neighbours. The excess of the data on the second neighbour, about 0.02 of
the lead amplitude, is the far-side floor of item 6. The noise-free arm drops the 49 (X) and 21 (Y) planes where the
fitted model peaks on another strip than the data.

**Limit.** The `ws_sps` cache gives a data second/first of 0.154 (X) and 0.230 (Y). Paper II's §2 quotes 0.19 and 0.26
from the final cache builder (`sps_build_cache`, 2 218 tracks). The two caches differ in their channel censoring and
in their event selection. For this reason we compare the model and the data plane by plane on one cache, and quote the
result as a fraction of the measured value.

### Proposed text

**Paper II, `papers/paper2/sections/04_forward_model.tex:21-22`.** Replace "There are no fitted couplings between
strips: the fractions of \cref{sec:kernel} are what \cref{eq:sigma} and the RC term produce, not parameters." with:

> There are no fitted couplings between strips. With the constants of \cref{tab:calib} and the diffusion of the beam
> gas, the model fitted to the tracks of \cref{fig:kernel_forms} reproduces the first-neighbour fraction in both views.
> However, it gives only about two thirds of the measured second neighbour, in both views. This excess of the data is
> the far-side floor of \cref{sec:kernel}, which the model does not contain.

The conclusions (`papers/paper2/sections/10_conclusions.tex:3-4`, "no fitted coupling between strips") and the
abstract (`papers/paper2/main.tex:33-34`) stay correct, since they claim only that no coupling is fitted.

## 5. R7: the cost of the X asymmetry on the pass-1 model

**What we did.** `r7_xasym_toy.py` is `sps_beam_test_26/analysis/cloud_basics/xasym_toy.py` with three changes. It
uses the pass-1 golden bundle of chamber A (RC kernel, σ0 0.30 mm) and its calibration cache, in place of the retired
r06 copy-kernel bundle (σ0 0.42 mm). It pins t0 at the bundle's latency, as pass 1 does. It fits with the production
fit (`wft.reco._fit_once`, LM). Everything else is unchanged. For each of 400 bench events, the charge profile comes
from a fit pinned to the reference track. Waveforms are generated at the reference track with and without a copy of
each strip's pulse onto one neighbour (0.13 times the pulse, 114 ns late), with each strip's noise and the ADC ceiling.
They are refitted with the symmetric model, two noise seeds each, and the arms are paired event by event.

**What we see** (`r7_xasym_A.json`).

| quantity | copy on the low side | copy on the high side | before (r06 bundle, §43) |
|---|---|---|---|
| mean angle shift, all bench angles | −0.070 ± 0.006° | +0.090 ± 0.006° | −0.051 / +0.060° |
| shift at normal incidence (\|tan\| < 0.05, 174 fits) | −0.232 ± 0.013° | +0.224 ± 0.010° | ∓0.19° |
| added spread per track (s68) | 0.131° | 0.142° | 0.13° |
| position pull at the charge-centroid time | −70 µm | +63 µm | −67 / +58 µm |
| median χ²/dof (closure 0.98) | 4.9 | 3.7 | 3.3–4.4 |

The added spread of 0.13 to 0.14° per track increases chamber A's X resolution by 0.012° in quadrature at 0.76° (the
map angles of Paper I) and by 0.009° at 0.99° (the bow only). The closure arm has a bias of −0.001° and a spread of
0.010°, so the toy itself is clean.

**Limit.** The copy is sized by the stacked pulse (0.13 of the centre, FINDINGS §42). On the pass-1 footprint it
changes the head-on charge asymmetry aQ by about 0.12, against 0.165 measured. If the copy were instead sized to
reproduce the measured aQ, the costs would grow by up to about 1.4 times. The October toy found the same mismatch on the
r06 footprint (0.118 against 0.165).

### Proposed text

**Paper II, `papers/paper2/sections/04_forward_model.tex:126-128`.** Replace "In a simulation with the asymmetry put
in, its cost is $-0.05$\textdegree{} on the mean angle, $\mp0.19$\textdegree{} for tracks at normal incidence depending
on the side, and $+0.007$\textdegree{} on the resolution." with:

> We estimate its cost with a simulation of chamber~A. The waveforms are generated with the asymmetry put in, and
> fitted with the symmetric model of \cref{tab:calib}, with $t_0$ fixed by the trigger as in the reconstruction. The
> mean angle moves by $-0.07$ or $+0.09$\textdegree{}, depending on the side of the copy. For tracks at normal
> incidence it moves by $\mp0.23$\textdegree{}. The resolution increases by 0.01\textdegree{}.

## 6. Two coupling facts, and the coupling report

**The direct capacitive pulse.** A pulse on one readout strip couples to its neighbour through their mutual
capacitance. Since the amplifier holds its input near ground, the neighbour sees a short pulse shaped like a
derivative, which leads the main pulse. With the resistive strips as built, over the borders of the pad columns, a
strip has 16.1 to 17.2 pF to each neighbour. The pulse on the neighbour is then 2.9 to 3.2 % of the main peak at the
assumed DREAM input (300 Ω, 1000 pF, 230 ns peaking), and 1.1 to 6.9 % over the range of that input. It leads the
main pulse by 38 to 120 ns. Source: `docs/detector_spec/stackup_3498A/capacitance/pulse_coupling_esl486.md`, update
2026-12-17 of its `REPORT.md`. The technical report already quotes it (`T2b_readout.tex`, `app:capacitance`).

**The far-side floor.** On chamber A, the neighbour on the far side of the leading strip carries 6 to 7 % (X) and
about 10 % (Y) of the leading strip, independent of where the charge lands in the strip, where a Gaussian footprint
falls to about 4 % (`papers/paper2/hits_daq/REVIEW_COUPLING_2026-11-09.md`, Q1 and Q5; report_coupling §3–4). The
imaging of the resistive strips gives at most 0.8 % there (data 7.6 % at the strip edge). The direct pulse is too small
and has the wrong shape. So the floor has no calculated origin. Item 4 shows the same floor from the other side: the
model misses a third of the second neighbour.

**The coupling report used the old capacitances.** `papers/paper2/hits_daq/report_coupling/report.html` (rebuilt
2026-12-16 for the imaging route) still quoted the direct coupling as 2 to 2.5 %, which is the case of strips centred
on the pad columns. We changed its generator, `papers/paper2/hits_daq/coupling/make_report.py`, to read the as-built
rows of `pulse_coupling_esl486.md` (function `direct_coupling`), and rebuilt the report. The verdict box and the
mechanism table now say 2.9 to 3.2 % (1.1 to 6.9 %), leading by 38 to 120 ns, with C_is 16.1 to 17.2 pF. The
rebuild also picked up the rename "Paper IIb" → "Paper III" that was already in the generator. Nothing else changed.

### Proposed text

**Paper II, `papers/paper2/sections/02_signal_formation.tex`, after line 21** (after "where the Y view is symmetric
within 0.01~\cite{paperI}."):

> Two further effects put charge on the neighbouring strips, and the model contains neither. The first is the direct
> capacitance between neighbouring readout strips. With the resistive strips as built, a pulse on one strip induces on
> its neighbour a short pulse of about 3\,\% of the main peak, shaped like a derivative and leading the main pulse
> (1.1 to 6.9\,\% over the possible input impedances of the electronics)~\cite{paperItr}. The second is a floor on the
> far side of the track. On chamber~A the strip on the far side of the leading strip carries 6 to 7\,\% (X) and about
> 10\,\% (Y) of the leading strip's charge, independent of where the charge lands in the strip. A Gaussian footprint
> gives about 4\,\% there. We have not found the physical origin of this floor.

**Optional, Paper II, `04_forward_model.tex:121-124`** (X asymmetry paragraph): "The direct capacitive pulse of
\cref{sec:kernel} is four times smaller than this copy and leads the main pulse instead of following it, so it is not
the cause."

## Files

- `r8_kernel_overlay.py`: R8, the model against the neighbour fractions (writes `r8_raw700.json` and a rows pickle;
  `--from-rows` re-summarises without refitting).
- `r8_plot.py`: `figures/r8_overlay.png`.
- `r7_xasym_toy.py`: R7 (writes `r7_xasym_A.json`).
- `collect_results.py`: `results.json`.
- `r8_raw700.json`, `r7_xasym_A.json`: copies of the run outputs.
- Changed outside this folder: `docs/PARAMETERS.md` (lines 70, 123, 133),
  `docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md` (lines 204, 231),
  `papers/paper2/hits_daq/coupling/make_report.py` and `papers/paper2/hits_daq/report_coupling/report.html`.
- Scratch: `$WORK_DATA/paper2_update/ws5/` (EOS copies of the A and E pass-1 bundles, chamber A's calibration cache,
  the three run-71 caches and kernel npz, the R8 rows pickle). Delete it when WS6 is done.

## Open points

- **σ0 uncertainty.** We recommend the range over "± 0.05 mm". Dylan decides which one the papers carry.
- **A home for the imaging calculation.** The X origin of σ0 rests on `hits_daq/coupling` (imaging kernels on
  lxplus). Neither paper contains it yet.
- **The chamber-to-chamber spread of the bench σ0** (0.17 to 0.32 mm) is not explained.
- **The k_w remainder** of up to 3 % (B −3.2 %, C +2.6 %) is not traced.
- **Two caches for the kernel.** The `ws_sps` and the final cache builder differ by 0.03 to 0.04 on second/first. R8
  is quoted as a fraction for this reason. Rerunning R8 on the final builder needs `sps_build_cache` on the raw files.
- **Code comments still say "avalanche + induction"**: `wft/model.py` (docstring of `build_matrix_rc`) and the σ0
  source string in `rerun/calib/physics_inputs.json`. They do not change any result, and we did not edit them.
