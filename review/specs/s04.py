TARGET = 'paper2/sections/04_forward_model.tex'
OUT = 'P2_S04_forward_model'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, Section 4 (The waveform forward model and its calibration): update of 2026-12-21'
INTRO = ("Section 4 gets the model corrections of the audit of 2026-12-21 and the numbers of WS1 and WS5. The calibration "
         "chain gains the per-mounting map of the drift direction as its last step (D1), and the bow step is described "
         "as Paper I describes it. The fitter is named (Levenberg-Marquardt, t0 pinned on the bench and free in the beam), "
         "sigma0 is given with its definition, its measured range and its origin (D5), the gap behind each drift velocity "
         "is stated and k_w is explained with Paper I's two velocities, and the sheet resistance replaces the open "
         "question on D_RC (D6). The traps paragraph is split into its four lessons, the X-asymmetry costs come from the "
         "pass-1 model (R7), and the position factor K becomes alpha. The askDylan box on the CF4 D_p is "
         "answered by WS4 (hunk 21). The askDylan box on k_w transfer / the known angle and the 0.98 are left untouched: "
         "they wait for D2.")
HUNKS = [
    dict(id='1', title='4.1: the X footprint is not a Gaussian',
         old=r'''In the Y view it then spreads along the resistive strips, its variance growing by
$2\,D_{RC}\,s$ at a time $s$ after landing; in the X view it does not.''',
         new=r'''In the Y view the charge then spreads along the resistive strips, and its variance grows by
$2\,D_{RC}\,s$ at a time $s$ after landing. In the X view the charge does not spread in this way. However, on X the
prompt footprint is the image of the resistive strips on the pads (\cref{sec:kernel}). This image is not a Gaussian,
and it depends on where the charge lands relative to the resistive strips. The model describes it by one Gaussian of
width $\sigma_0$.''',
         note="Audit §5 'strip registration and the X footprint' and new_physics/findings.md row 7: on X the physical "
              "footprint is the two-column image of the resistive strips (ws5_model/README.md §1, results.json "
              "sigma0.physics.x_imaging_gauss_equiv_mm 0.26-0.34 mm), modelled as one Gaussian. Stated as a limitation. "
              "The semicolon sentence is split. Needs the pad plane and the imaging origin in §2 (the §2 agent's hunks)."),
    dict(id='2', title='4.1: the neighbour fractions and the model (R8)',
         old=r'''There are no fitted couplings between strips: the fractions of \cref{sec:kernel} are what
\cref{eq:sigma} and the RC term produce, not parameters.''',
         new=r'''There are no fitted couplings between strips. The fractions of \cref{sec:kernel} are therefore not parameters of
the model. With the constants of chamber~E and the diffusion of the beam gas, the model reproduces the measured
first-neighbour fraction, but only about two thirds of the second neighbour (\cref{sec:kernel}).''',
         note="R8 (ws5_model/README.md §4; results.json R8_kernel_overlay.summary: first neighbour model 0.368/0.374 vs "
              "data 0.374/0.377; second/first 0.68 (X) and 0.71 (Y) of the data). The old claim 'the fractions are "
              "what the model produces' is not supported. The full comparison and the far-side floor are in the §2 "
              "review (P2_S02 hunk 6), so §4 only states the result and points there. If the §2 hunk is rejected, "
              "this hunk needs WS5's longer wording (ws5_model/README.md §4 'Proposed text')."),
    dict(id='3', title='4.1: the fitter, t0 and the censoring',
         start=r'The model is linear in the $q_k$. For given $(p_0, w, t_0)$',
         end=r'they are treated as unknown, not as zero charge.',
         new=r'''The model is linear in the $q_k$. For given $(p_0, w, t_0)$ they are solved by non-negative least squares.
The three geometric parameters are then found by a Levenberg--Marquardt minimisation of the $\chi^2$ over every sample
of every strip in a window around the candidate, with the noise of each strip measured from the data. On the bench
$t_0$ is fixed by the trigger (\cref{sec:calibration}). In the beam $t_0$ is a free parameter of the fit, kept within
180\,ns of its starting value. Samples at the ADC ceiling enter the fit only as lower limits. Channels known to be dead
are censored. Their charge is treated as unknown, not as zero.''',
         note="kernel_calib/findings.md row 6; ws5_model/README.md §1 'The fitter' (results.json sigma0.fitter, sigma0.t0: "
              "LM since 3597bcc9, LM_T0_RANGE ±180 ns; bench prior 0.05 ns; SPS free). Paper I 03_setup.tex:70 says the "
              "same. I left out WS5's reason 'the trigger is not synchronous with the readout clock', which I could not "
              "source. New and checked in the code: saturated samples are lower bounds (Tobit-like active set, "
              "wft/model.py:129-136 SAT_SOLVE and Censor docstring), not 'unknown'; dead channels are unknown. Paper I "
              "03_setup.tex:79-80 already says 'saturated samples enter only as lower limits'."),
    dict(id='4', title='4.1: the angle conversion on the bench',
         old=r'''and $k_w$ a scale factor of order one, both measured per view (\cref{sec:calibration}).''',
         new=r'''and $k_w$ a scale factor of order one, both measured per view (\cref{sec:calibration}). On the bench the tilt and
the scale also vary with the position of the track in the chamber. The bow correction and the map of the drift
direction, the last two steps of the calibration, describe this variation.''',
         note="D1: the map is part of the angle, so eq. (tan) is introduced as the constant part. Form from "
              "docs/PARAMETERS.md §3 (tan = (w - w0)/(k_w v (1 + S(U,W))) - A(U,W)). The equation itself is kept."),
    dict(id='5', title='4.2: what the calibration takes from where',
         start=r'Every constant of the model is measured per chamber and per run condition',
         end=r'no constant is taken from them.',
         new=r'''Every constant of the model except the prompt footprint $\sigma_0$, which is one value for all chambers, is measured
per chamber and per run condition, in a fixed order, starting from nothing (\cref{tab:calib}). Hit times enter once, to
find the candidate tracks and a first alignment with the reference tracker. No constant is taken from them. The
reference angles enter in steps 5 and 6, where they set the angle scale and the map of the drift direction.''',
         note="crosspaper/findings.md row 44 (w0, k_w and the map are fitted to the M3 reference) and kernel_calib "
              "row 19 (sigma0 is one value for all). The semicolon is split."),
    dict(id='6', title='Step 1: how the pulse response is measured (fills the \\tbw)',
         start=r'\item \emph{Pulse response and trigger latency.}',
         end=r'so the latency is one number per view.',
         new=r'''\item \emph{Pulse response and trigger latency.} The response is measured from the chamber's own pulses in the X
  view. We take the two strips with the largest pulse in each clearly inclined track ($|\tan\theta|>0.22$), whose rising
  edge is not mixed with the pulse of a neighbour, if the peak lies between 500\,ADC counts and the ADC ceiling. The
  pulses are normalised to their peak and aligned at the time at which they reach half of it, and the response is their
  median. The X response is used for both views, because the average pulse shape of the Y view already contains the
  resistive spreading. On the bench the time $t_0$ is fixed by the trigger up to the phase of a 10\,ns clock, so the
  latency is one number per view.''',
         note="Fills the \\tbw from the code: wft/calibrate.py:138-182 (measure_templates; TEMPLATE_TAN_MIN 0.22, "
              "TEMPLATE_MIN_AMP 500, sat 3550, half-maximum alignment, median, baseline from t < -250 ns). 'On the bench' "
              "added for t0 (the beam is in hunk 3). The semicolon is split."),
    dict(id='7', title='Step 2: D_RC trades with D_p; the sheet resistance is in Section 2 (D6)',
         start=r'\item \emph{Resistive spreading.}',
         end=r"Chamber~E's value is the one measured in the beam.",
         new=r'''\item \emph{Resistive spreading.} $D_{RC}$ is fitted on unsaturated planes with $t_0$ pinned and the track position
  profiled, the other constants fixed. Chamber~E's value is the one measured in the beam. In the Y view the spreading
  along the resistive strips and the drift diffusion both widen the charge, so this fit trades $D_{RC}$ against $D_p$.
  With $D_p$ taken from the X view instead, $D_{RC}$ changes by 16 to 26\,\% on chambers A, B, D and E, and by a factor
  1.7 on chamber~C~\cite{paperItr}. \Cref{sec:kernel} converts the values of $D_{RC}$ into sheet resistances of the
  resistive strips.''',
         note="WS5 §3 (results.json sheet_resistance.joint_over_pass1: A 0.74, B 0.82, C 1.72, D 0.84, E 1.18) and "
              "kernel_calib/findings.md row 11; TR app:rhos (tab:rhosfit). The \\askStephan box on D_RC is in §2, not "
              "§4, and the §2 review (P2_S02 hunk 7) replaces it with the conversion to M-Ohm/sq and Paper I's "
              "per-chamber values (D6). So §4 only states the trade and points there. If the §2 hunk is rejected, "
              "drop the last sentence."),
    dict(id='8', title='Step 3: sigma0, its definition, range and origin (D5)',
         start=r'\item \emph{Footprint and diffusion.} $\sigma_0 = 0.30$\,mm for all chambers',
         end=r'measurement.',
         new=r'''\item \emph{Footprint and diffusion.} The prompt footprint $\sigma_0$ is the width of the charge of one depth bin at
  the start of the sample in which it lands. On X this width comes from the image of the resistive strips on the pads.
  On Y it comes from the spreading along the resistive strips during the first sample (\cref{sec:kernel}). Since the
  model also applies this spreading from the moment of landing, $\sigma_0$ and $D_{RC}$ share the early part of the
  spread on Y. On tracks at normal incidence $\sigma_0$ cannot be separated from the time origin $t_0$. An earlier $t_0$
  gives the charge more drift time and therefore more diffusion, so the fit then needs a smaller $\sigma_0$. For this
  reason $\sigma_0$ is measured with $t_0$ fixed. On the bench, with $t_0$ fixed by the trigger, the five chambers give
  0.17 to 0.32\,mm, 0.26\,mm on average. In the beam, with $t_0$ at the start of the charge column, chamber~E gives
  0.35\,mm. We use $\sigma_0 = 0.30$\,mm for all chambers and both views, a value inside the measured range of 0.17 to
  0.35\,mm. Changing $\sigma_0$ from 0.24 to 0.31\,mm on the bench changes the angle scale by 0.5 to 2.5\,\%, which
  $k_w$ absorbs, and the angle resolution by at most 0.08\textdegree.''',
         note="D5, WS5 §1 recommendation (results.json sigma0: bench_one_range 0.171-0.324, bench_one_mean 0.261, "
              "beam_E_column_start 0.35 ± 0.011, cost_summary dscale 0.5-2.5 %, ds68 <= 0.083°; origin "
              "sigma0.physics). THE D5 SWITCH is the single phrase 'a value inside the measured range of 0.17 to "
              "0.35\\,mm'. For the 12-17 proposal replace it by 'with an uncertainty of $\\pm0.05$\\,mm'. WS5 recommends "
              "the range, since ±0.05 does not cover chambers B and C (0.22, 0.17). The D_p sentence after this hunk "
              "is unchanged. The origin sentence relies on §2 introducing the imaging footprint (§2 agent)."),
    dict(id='9', title='Step 4: which gap the drift velocity uses',
         old=r'''\item \emph{Drift velocity.} $v$ is the gap divided by the duration of the charge column of the fitted tracks, with
  no gas simulation as a prior.''',
         new=r'''\item \emph{Drift velocity.} $v$ is the drift gap divided by the duration of the charge column of the fitted tracks,
  with no gas simulation as a prior. Paper~I calls this velocity the timing velocity, and the charge column the drift
  column~\cite{paperI}. The gap is measured without any timing, from the extent across the strips of inclined tracks
  (\cref{tab:calib}). Chamber~C has no such measurement, and we use 28\,mm for it.''',
         note="WS5 §2 and kernel_calib row 2 / crosspaper row 41: the gaps are rerun/calib/physics_inputs.json "
              "(A 28.08, B 31.12, C 28 adopted, D 29.44, E 30.48 mm), now a column of tab:calib (hunk 13). Paper I's "
              "names 'timing velocity' and 'drift column' (P1 05_gas.tex:22-24). Not in the text: E's input gap is "
              "stale; rerun/det4_gap/README.md:101 gives 28.6 ± 0.5 mm. That belongs to the known-angle question (D2)."),
    dict(id='10', title='Step 5: the bow, described as in Paper I',
         start=r'\item \emph{Angle mapping and bow.}',
         end=r'The chain is iterated once more and checked for convergence.',
         new=r'''\item \emph{Angle scale and bow.} $w_0$ and $k_w$ are measured against the reference angles. The alignment is
  redone with waveform positions. The bow correction of Paper~I is then measured and applied~\cite{paperI}. It describes
  the height of the mesh over the board and the tilt of the drift lines by quadratic surfaces, and the variation of the
  angle scale across the chamber by a linear term. The chain is iterated once more and checked for convergence.''',
         note="D1: 'map' is now the name of step 6, so step 5 says 'bow correction' (Paper I 04_angle.tex:50, TR "
              "T5_surfaces.tex:259-260) and the item title changes from 'Angle mapping and bow'. Bow block terms: "
              "docs/PARAMETERS.md §3 (a: quadratic tilt, h: quadratic mesh height, s: linear scale)."),
    dict(id='11', title='Step 6 (new): the map of the drift direction (D1)',
         old=r'\end{enumerate}',
         new=r'''  \item \emph{Map of the drift direction.} The bow correction describes the tilt of the drift lines by a quadratic
  surface. However, the drift lines are tilted by the slopes of both the mesh and the cathode, and the cathode changes
  from one mounting of a chamber to the next~\cite{paperItr}. As the last step we therefore fit a map of the drift
  direction for each mounting (for each run on chamber~C), as Paper~I does~\cite{paperI}. The map is a smooth function
  (a cubic spline) of the reconstructed position of the track. It gives the tilt of the drift lines and a local scale of
  the angle. It is fitted to the reference tracks in the interior of the chamber, and $w_0$ and $k_w$ are then measured
  again with the map applied. Since the map is fitted to the reference tracks, every resolution quoted with it is
  cross-validated. The data of a mounting are divided into five blocks of time, and the tracks of each block are
  converted with a map and constants fitted without that block. Chamber~E has no map, because on chamber~E the map gains
  less than 4\,\% and makes the angles worse near the edges~\cite{paperItr}. On chamber~A the map improves the angle
  resolution from 0.99\textdegree{} (X) and 0.90\textdegree{} (Y) with the bow correction alone to 0.76\textdegree{} and
  0.69\textdegree. We quote the bench angles with the map, as Paper~I does, and next to them the angles with the bow
  correction alone.
\end{enumerate}''',
         note="D1: the map is the last step of the chain; both footings are quoted. Description from Paper I "
              "04_angle.tex:43-51, TR T5_surfaces.tex:258-268 and 327-332 (E: +0.2 % X, +3.7 % Y, worse by 0.5/1.0° in "
              "the edge zone; C: one map per run) and docs/PARAMETERS.md §3 'phi' (w0, k_w re-measured after the map). "
              "Numbers: ws1_angles/results.json fleet A (0.76/0.69 map, 0.99/0.90 bow only, same tracks)."),
    dict(id='12', title='Convergence; k_w 0.93 to 1.08 in both directions, mostly the gap',
         start=r'Templates, latency, $D_{RC}$, $w_0$, $k_w$ and the bow converge',
         end=r'and $k_w$ carries the difference.',
         new=r'''Templates, latency, $D_{RC}$, $w_0$, $k_w$ and the bow converge at the first check on every chamber. The alignment along
the drift direction needed one more iteration on three chambers. The map of step 6 is made once, on the final tables of
this chain.

At the end of step 5, $k_w$ lies between 0.93 and 1.08, above one on some chambers and below one on others
(\cref{tab:calib}). The product $k_w v$ is the velocity that makes the fitted angles agree with the reference angles,
which Paper~I calls the angle-scale velocity~\cite{paperI}. $k_w$ is therefore the ratio of the angle-scale velocity to
the timing velocity. Most of $k_w$ is the error of the gap used for the timing velocity. Paper~I measures the gap a
second way, as the product of the angle-scale velocity and the duration of the drift column. The ratio of that gap to
the gap used here is 0.97 to 1.05, and it follows $k_w$ from chamber to chamber (correlation 0.93 over the five
chambers). The two extreme values of $k_w$, 0.93 to 0.96 on chamber~E and 1.08 on chamber~C, belong to the two
chambers whose gap is least certain. A remainder of up to 3\,\% is not explained. The bench angles do not depend on
the gap, since $k_w v$ is measured against the reference.''',
         note="WS5 §2 (results.json kw: range 0.933-1.08, per_chamber ratio_vT_over_input 0.969-1.051, "
              "corr_kw_vs_gap_ratio 0.926, remainder_pct -3.2..+2.6). Audit §3: '1.00 to 1.08, in one direction' was "
              "wrong. The \\askDylan box that follows (k_w transfer, 0.98) is NOT touched: it waits for D2. 'At the end "
              "of step 5' because the quoted k_w are the golden bundles before the map. The convergence sentence is only split at "
              "its semicolon, 'three' gets its noun (PASS1_STATUS: B, C, E), and one sentence says the map is made "
              "after the convergence check."),
    dict(id='13', title='tab:calib: the gap and k_w columns, the bench gas',
         start=r'\caption{Constants of the forward model for the five chambers on the bench (their long runs).',
         end=r'E & 0.30 & 0.020  & 2.2 & 33.0 & 24 \\',
         new=r'''\caption{Constants of the forward model for the five chambers on the bench (their long runs, Ar/iC$_4$H$_{10}$
  95/5). The gap is the one used for the drift velocity $v$ (step 4); for chamber~C it is an adopted value (*), not a
  measurement. $k_w$ is given for the X and Y views at the end of step 5. $D_{RC}$ of chamber~E is the beam value. $K$ is the number of depth bins.}
  \label{tab:calib}
  \begin{tabular}{@{}lccccccc@{}}
    \toprule
    chamber & $\sigma_0$ [mm] & $D_p$ [mm/$\sqrt{\mathrm{ns}}$] & $D_{RC}$ [$10^{-4}$\,mm$^2$/ns] & gap [mm] & $v$ [\textmu m/ns] & $k_w$ (X/Y) & $K$ \\
    \midrule
    A & 0.30 & 0.023  & 3.8 & 28.1 & 35.8 & 1.04/1.01 & 24 \\
    B & 0.30 & 0.025  & 5.1 & 31.1 & 39.3 & 0.98/0.98 & 24 \\
    C & 0.30 & 0.018  & 4.6 & 28.0* & 24.2 & 1.08/1.08 & 24 \\
    D & 0.30 & 0.0225 & 6.8 & 29.4 & 36.8 & 1.00/1.01 & 24 \\
    E & 0.30 & 0.020  & 2.2 & 30.5 & 33.0 & 0.93/0.96 & 24 \\''',
         note="Two columns added (WS5 §2 'optional'): gaps rerun/calib/physics_inputs.json, k_w EOS golden w0kw.json "
              "(ws5 results.json kw.per_chamber). The other columns are unchanged (audit §7: verified against the "
              "bundles). The bench gas is named once (crosspaper row 53). The header 'depth bins $K$' becomes $K$, explained in the caption, so that the table fits the text width (checked in a build)."),
    dict(id='14', title='4.3: the traps paragraph, split into its four lessons',
         start=r'Three things were got wrong before the chain above was fixed',
         end=r'the gas constants ($v$, $D_p$, the gain) do not.',
         new=r'''Four lessons came out of the work that led to the chain above. In each case a wrong choice does not make the fit
worse, so the $\chi^2$ gives no warning.

First, the alignment of the chamber with the reference tracker must be made with the waveform fit. A reference
position taken from an alignment made with hit times biases the fitted $v$ by 3 to 15\,\%. For this reason the alignment is redone
with waveform positions (step 5), and the fits of the calibration leave the track position free.

Second, the fit of the waveforms cannot measure the drift velocity, because its $\chi^2$ is flat along $v$. The
duration of the charge column does measure it. For this reason $v$ is taken from the column duration (step 4), and
not from the fit or from a gas simulation.

Third, the couplings between strips must not be fitted freely. A set of free coupling amplitudes between strips, which
we used before the RC term, has a direction that the cosmic data do not constrain. Fitted freely, it returned a second
neighbour larger than the first on four chambers, with ratios of 1.14 to 2.12. This is not physical, since charge
reaches the second neighbour only through the first (\cref{sec:kernel}).

Fourth, a calibration is a property of a chamber \emph{and} of its conditions. The readout constants differ little
between the beam and the bench. The pulse response measured on the bench is used in the beam. The footprint
$\sigma_0$ is 0.35\,mm in the beam and 0.17 to 0.32\,mm on the bench (step 3). $D_{RC}$ of chamber~E is
$2.2\times10^{-4}$\,mm$^2$/ns in the beam, against 2.6 and $2.8\times10^{-4}$\,mm$^2$/ns from two readings on the
bench~\cite{paperItr}. The gas constants ($v$, $D_p$, the gain) do not carry over.''',
         note="Audit §3 and kernel_calib rows 15-17. The 3-15 % trap and the v-from-the-column rule are two lessons "
              "(rerun/history/LESSONS.md:113 for 2026-10-23, :115 for 2026-10-24). 'every chamber' becomes four "
              "chambers, c2/c1 1.14 (A), 1.53 (B), 1.75 (D), 2.12 (E) (CLAUDE.md; C was not in the list). 'Carry from "
              "the beam to the bench' is too strong for sigma0 and D_RC (WS5 §1, results.json sigma0, "
              "sheet_resistance.tr_readings_D_1e4.E); the pulse response goes from the bench to the beam. "
              "'Each is silent' is written out."),
    dict(id='15', title='4.3: the SPS diffusion paragraph, opening',
         start=r'The last point can be quantified on the beam data themselves.',
         end=r'(0.0049 to 0.0054 at these fields).',
         new=r'''That the gas constants do not carry over can be measured on the beam data themselves. The rows of chamber~E at
the known angle in Ar/CO$_2$/iC$_4$H$_{10}$ 93/5/2 were fitted with the bench diffusion constant, $D_p = 0.020$.
However, the drift in this gas was three to four times slower than in the Ar/iC$_4$H$_{10}$ 95/5 of the bench.
Magboltz gives $D_p = 0.005$ for this gas (0.0049 to 0.0054 at these fields).''',
         note="'The last point' no longer points anywhere after hunk 14. The semicolon is split; the two gases are "
              "named (docs/GAS_MIXTURES.md: CO2 epoch 93/5/2; crosspaper row 53). Every number is unchanged (audit §7: "
              "verified). The rest of the paragraph and the \\askDylan box on the CF4 D_p are hunk 21 (WS4)."),
    dict(id='16', title='4.3: the X asymmetry, how it varies across a board',
         start=r'On every June board the two neighbors of the X strip with the most charge are unequal.',
         end=r'and it changes smoothly across the board.',
         new=r'''On the June boards the two neighbours of the X strip with the most charge are unequal. On chamber~A the excess on
one side looks like a copy of the central pulse, about 0.13 times its size and 110\,ns late. The asymmetry changes
smoothly across each board, and it can take both signs on one board.''',
         note="crosspaper row 48: TR T2_design_production.tex:96-98 (C averages -0.02; 'takes both signs on one "
              "board'); the next sentence of the paragraph already cites the TR. 'neighbors' gets the section's spelling. Numbers unchanged."),
    dict(id='17', title='4.3: the X asymmetry is not the capacitive coupling',
         old=r'''and it does not give a
constant part seen on chamber~A.''',
         new=r'''and it does not give a
constant part seen on chamber~A. The direct capacitive pulse between neighbouring strips is about four times smaller
than this copy, and it leads the main pulse instead of following it, so it is not the cause (\cref{sec:kernel} and~\cite{paperItr}).''',
         note="WS5 §6 (results.json coupling.direct_pulse_pct_nominal 2.9-3.2 %, lead 38-120 ns) and TR "
              "T2_design_production.tex:101-103, which says the same. The pulse is introduced in §2 (P2_S02 hunk 6). Optional."),
    dict(id='18', title='4.3: the cost of the X asymmetry on the pass-1 model (R7)',
         start=r'In a simulation with the asymmetry put in, its cost is',
         end=r'and $+0.007$\textdegree{} on the resolution.',
         new=r'''We estimate its cost with a simulation of chamber~A. The waveforms are generated with the asymmetry put in, and
fitted with the symmetric model of \cref{tab:calib}, with $t_0$ fixed by the trigger as in the reconstruction. The mean
angle moves by $-0.07$ or $+0.09$\textdegree{}, depending on the side of the copy. For tracks at normal incidence it
moves by $\mp0.23$\textdegree{}. The resolution increases by 0.01\textdegree{}. In this simulation the copy has the size
measured on the stacked pulse. If it were sized to reproduce the measured charge asymmetry of tracks at normal
incidence instead, the costs would be up to about 1.4 times larger.''',
         note="R7 (ws5_model/README.md §5, r7_xasym_A.json; results.json R7_xasym_cost: bias -0.072/+0.090°, head-on "
              "-0.232/+0.224°, s68 0.13-0.14° per track -> +0.012° in quadrature at 0.76°). The old numbers came from the "
              "retired r06 copy-kernel bundle. The last two sentences are WS5's stated limit (aQ 0.12 vs 0.165)."),
    dict(id='19', title='4.3: the position factor K becomes alpha; when it was fitted',
         start=r'The asymmetry also moves the fitted X position.',
         end=r'since it moves only the position at the mesh.',
         new=r'''The asymmetry also moves the fitted X position. We measure this against the reference tracks of the bench. On each
board we make a map of the bias of the raw three-strip centroid, in cells of 50\,mm. The X residual of the fit follows
this centroid-bias map with one factor, $\alpha=-0.77\pm0.13$. We fitted $\alpha$ to all bench runs with an earlier
version of the reconstruction, and we checked it, without fitting it again, on the reconstruction used in this paper.
The centroid-bias maps are usable only on chambers A and B, since the other boards have too few tracks per cell. After
the alignment removes the mean of the board, the shift is at most 44\,\textmu m (chamber~A) and 116\,\textmu m
(chamber~B) in one cell. Correcting the positions with $\alpha$ times the centroid-bias map and aligning again changes
the position resolution by at most 5\,\textmu m. The correction does not change the angle, since it moves only the
position at the mesh.''',
         note="K clashes with the number of depth bins K (crosspaper row 50); the factor becomes alpha (no other alpha "
              "in Paper II). kernel_calib row 13: K was regressed on the pre-pass-1 x_p0 of 2026-10-21 (wft/xasym.py) and "
              "only checked on pass 1 (rerun/paper1_floor/xasym_sys.py: B 460 -> 455 µm, so 'less than 5' becomes 'at "
              "most 5'). 'map' becomes 'centroid-bias map', since 'the map' is now the map of the drift direction."),
    dict(id='20', title='Source comment: K renamed',
         start=r'% K: wft/xasym.py and xasym_maps.json',
         end=r'(reconciled: no later study gives another K).',
         subs=[(r'% K: wft/xasym.py', r'% alpha (called K before 2026-12-21; renamed, K is the number of depth bins): wft/xasym.py'),
               (r'% K is an empirical regression', r'% alpha is an empirical regression'),
               (r'gives another K).', r'gives another alpha).')],
         note="Comment only, to keep the source note in step with hunk 19."),
    dict(id='21', title='4.3: the CF4 known-angle rows at the Magboltz D_p (answers the askDylan, WS4)',
         start=r'The summed $\chi^2$ nevertheless',
         end=r'$0.98\pm0.03$ is quoted, or state the bench value as used?}',
         new=r'''On this row the summed $\chi^2$ nevertheless favours the bench value. The summed $\chi^2$ is carried by the minority
of planes with charge off the track (\cref{sec:tiers}), which a wide diffusion partly absorbs. On this row, a constant
fitted on a summed $\chi^2$ would therefore come out too large. The slope is robust to the error at the per-cent level.

The rows at the known angle (\cref{sec:knownangle}), in Ar/CF$_4$/iC$_4$H$_{10}$ and during the change to it from the
CO$_2$ mixture, were refitted in the same way with the Magboltz value of their gas, $D_p = 0.0054$ to $0.0058$. This
increases the fitted slope of the inclined view by 0.65\,\% on average (between $-0.2$ and $+1.5$\,\% per setting).
The known-angle ratio of \cref{sec:knownangle} therefore increases by about 0.6\,\%. On these rows 75 to 91\,\% of the
inclined planes fit better at the gas value. Unlike on the CO$_2$ row, the summed $\chi^2$ of the inclined view also
favours the gas value on every setting, by 5 to 22\,\%.''',
         note="WS4 (papers/paper2/update_2026-12-21/ws4_cf4_dp/README.md, results/results.json): the 13 known-angle "
              "settings refitted at D_p 0.0054-0.0058 (Magboltz, gas-fit composition; run 60 by the flush fraction). "
              "Slope s_y +0.65 % mean (-0.17 to +1.47 %; CF4 +0.54 %, run 60 +0.72 %); 75-91 % of Y planes prefer the "
              "new D_p; summed chi2 Y -5 to -22 % on all 13 (X falls on 11 of 13). The 'too large' statement is scoped "
              "to the CO2 row, which is where it was measured (on these rows the summed chi2 prefers the gas value). "
              "No absolute ratio is quoted: the value and its convention are D2 (WS3, "
              "update_2026-12-21/ws3_known_angle/KNOWN_ANGLE_D2.md). The box removed here mentioned the 0.98 only as "
              "the number awaiting this refit; the 0.98 of section 7.1 and the k_w askDylan box are untouched. "
              "Colon and semicolon sentences split."),
]
