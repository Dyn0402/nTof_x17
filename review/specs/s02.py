TARGET = 'paper2/sections/02_signal_formation.tex'
OUT = 'P2_S02_signal_formation'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, Section 2 (Signal formation): update of 2026-12-21'
INTRO = ("Section 2 described the readout as two layers of strips and attributed the prompt footprint to the avalanche "
         "and the induction. Both are wrong in the light of the ledger and of WS5. The suggestions introduce the pad "
         "plane and the registration of the resistive strips (1), give the footprint its physical origin in each view "
         "(2), cite the technical report for the X asymmetry (4), add the two coupling facts and the comparison of the "
         "model with the measured neighbour fractions (6, WS5 R8), replace the askStephan box on D_RC by the sheet "
         "resistance of Paper I (7, D6), and drop the sharing cartoon, which draws the retired copy kernel (8). "
         "The field labels 243, 156 and 96 V/cm are left alone: they use chamber E's 28.8 mm SPS gap, which waits for "
         "Dylan's decision D2.")
HUNKS = [
    dict(id='1', title='The readout: one plane of pads, and the resistive strips over the pad borders',
         old=r'''An electron cloud that has drifted for a time $u$ arrives at the mesh with a lateral width set by transverse
diffusion, is multiplied, and induces its signal through the resistive layer onto the two layers of readout strips
below (\cref{fig:sharing_cartoon}).''',
         new=r'''An electron cloud that has drifted for a time $u$ arrives at the mesh with a lateral width set by transverse
diffusion, and it is multiplied in the amplification gap. The charge of the avalanche lands on the resistive strips.
These run along $y$ and are 486\,\textmu m wide on a 780\,\textmu m pitch~\cite{paperI}. Below them, behind an
insulator of 53\,\textmu m, lies a single readout plane of square copper pads, 0.68\,mm wide on a 0.78\,mm pitch. The
pads alternate between the two views in a checkerboard, and each pad is joined by a via to an X strip or to a Y strip
in the layers below. The charge on the resistive strips induces its signal on the pads, so both views see the charge
of the same avalanche. The gaps between the resistive strips lie over the centres of the pads. Each resistive strip
therefore lies over the border between two columns of pads.''',
         note="Audit section 3 (WRONG): 'two layers of readout strips'. The readout is one plane of 0.68 mm pads on a "
              "0.78 mm pitch in a checkerboard, each joined by a via to an X or a Y strip (ledger "
              "docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md section 1; Paper I 02_chambers.tex:27-34 and "
              "tab:parameters). Resistive strips 486 on 780 um along y, gaps over the pad centres (ledger section 2, "
              "locked 12-16). The registration sentence is needed by hunk 2 (footprint on X) and by section 4's "
              "X-asymmetry paragraph, which talks of 'registration against the pads' with the pads never introduced "
              "(kernel_calib/findings.md 9). The reference to fig:sharing_cartoon goes with hunk 8; if hunk 8 is "
              "rejected, put '(\\cref{fig:sharing_cartoon})' back at the end of the first sentence."),
    dict(id='2', title='The three spreads; the origin of the prompt footprint',
         start=r'Three things put the charge of one depth on more than one strip.',
         end=r'with a variance that grows linearly with the time since it landed.',
         new=r'''Three things put the charge of one depth on more than one strip. The first is the diffusion during the
drift, whose width grows as $\sqrt{u}$. The second is a prompt footprint with which the charge reaches the readout,
and which is the same for every depth. The avalanche and the induction through the insulator are much narrower than a
strip (about 0.03 and 0.05\,mm), so they do not set this footprint. In the X view, which measures the coordinate
across the resistive strips, the footprint comes from the resistive strips themselves. The charge that lands on a
resistive strip is seen at once by the two columns of pads below it. A calculation of the induced signals for the
board as built gives a footprint equivalent to a Gaussian of 0.26 to 0.34\,mm, depending on how much of the signal is
induced by the ions. In the Y view the footprint is the spreading of the charge along the resistive strip during the
first sample. With the spreading constants of \cref{tab:calib} this spreading reaches 0.16 to 0.29\,mm. The third
thing is this spreading itself. The charge deposited on a resistive strip does not stay where it landed. It spreads
along the strip as on an RC line, with a variance that grows linearly with the time since it landed. In the Y view the
footprint and this spreading therefore share the first sample, and we have no measurement of how they divide it.%
\askDylan{The imaging calculation behind the 0.26--0.34\,mm (in \texttt{hits\_daq/coupling}) has no home in a
paper yet. A short appendix here, or the technical report?}''',
         note="WS5 (D5): the avalanche (0.025 mm) and the static induction through the 53 um insulator (0.05 mm) "
              "cannot give 0.3 mm (results.json sigma0.physics avalanche_mm, static_induction_mm_53um). X: imaging "
              "by the resistive strips over the pad borders, Gaussian-equivalent 0.259 (no ions) to 0.339 mm (ions), "
              "x_imaging_gauss_equiv_mm, from hits_daq/results/coupling_imaging_kernel.json. Y: sqrt(2 D_RC 60 ns) "
              "with the pass-1 D_RC = 0.16 (E) to 0.29 mm (D), y_rc_first_sample_sigma_mm. The last sentence is WS5's "
              "limit (README section 1, Y view). Text follows WS5's proposal for 02:5-8, adapted to the pads of "
              "hunk 1. The value sigma0 = 0.30 mm and its range (the D5 phrase) are in section 4, not here. "
              "The askDylan box is new: the imaging calculation needs a home (WS5 open points)."),
    dict(id='3', title='The spreading acts in the Y view only',
         old=r'''The resistive strips run along one direction, so this last term acts in one view only: the Y strips, which
measure the coordinate along the resistive strips, see the charge spread onto their neighbours over the following
samples, while the X strips, which measure the coordinate across them, do not.''',
         new=r'''Since the resistive strips run along $y$, this third term acts in one view only. The Y strips measure the
coordinate along the resistive strips, so they see the charge spread onto their neighbours over the following samples.
The X strips measure the coordinate across the resistive strips, and they do not see this spread. Panel (b) of
\cref{fig:forward_model} shows the profile of the charge of one depth when it lands and after it has spread along the
resistive strips.''',
         note="Style: the colon join becomes three sentences (audit 1h). The last sentence points to the physical "
              "picture in fig:forward_model (b), which replaces the sharing cartoon (hunk 8; PLAN WS6 'Figures')."),
    dict(id='4', title='The X asymmetry: cite the technical report',
         old=r'''The X view is not symmetric: the first neighbour on the low side is larger by 0.07 to
0.085 of the leading strip, where the Y view is symmetric within 0.01~\cite{paperI}.''',
         new=r'''The X view is not symmetric. The first neighbour on the low side is larger than the
first neighbour on the high side by 0.07 to 0.085 of the leading strip, while the Y view is symmetric within 0.01. The
technical report of Paper~I finds the same asymmetry on the bench, in the X view only, and attributes it to the
registration of the resistive strips against the pads~\cite{paperItr}. We discuss its effect on the reconstruction in
\cref{sec:traps}.''',
         note="Audit section 3 / crosspaper 1c: the asymmetry is not in Paper I v5, only in the technical report "
              "(T2_design_production.tex sec:xasym), so the key is paperItr. The report uses another definition "
              "(a_Q on bench head-on tracks: A +0.165, B +0.08, D +0.19, E +0.08, C -0.02), so the text says 'the same "
              "asymmetry' without comparing the numbers. 0.07-0.085 is chamber E in the beam "
              "(rerun/paper1_spsfigs/README.md:21), verified by the audit. The colon becomes a full stop."),
    dict(id='5', title='The readout window is that of the beam data',
         old=r'''The neighbour signals of the Y
view outlast the 3.84\,\textmu s readout window, so the long-time part of the spreading is bounded, not measured.''',
         subs=[(r'readout window,', r'readout window of the beam data,')],
         note="crosspaper 1c: 3.84 us = 64 samples of 60 ns is the SPS window. The bench records 32 samples "
              "(1.92 us)."),
    dict(id='6', title='Two coupling facts, and the model against the measured neighbour fractions',
         old=r'''The same quantities do not depend on the track angle in the view that stays at normal incidence.''',
         new=r'''Two further effects put charge on the neighbouring strips. The first is the direct capacitance between
neighbouring readout strips. With the resistive strips as built, a pulse on one strip induces on its neighbour a short
pulse of about 3\,\% of the main peak (1.1 to 6.9\,\% over the possible input impedances of the
electronics)~\cite{paperItr}. This pulse is shaped like a derivative of the main pulse and leads it. The second effect
is a floor on the far side of the track. On chamber~A, for bench tracks at normal incidence that land in the outer half
of the leading strip, the neighbour on the far side carries 6 to 7\,\% (X) and about 10\,\% (Y) of the signal of the
leading strip. This fraction does not fall further as the track moves towards the edge of the strip, while a Gaussian
footprint of the fitted width falls to about 4\,\% (X) and 7\,\% (Y). We have not found the physical origin of this
floor.

The forward model of \cref{sec:model} contains neither effect. We fitted the model to the beam tracks of
\cref{fig:kernel_forms}, with the constants of \cref{tab:calib} and the diffusion of the beam gas, and applied the same
estimator to the data and to the model. The model reproduces the first-neighbour fraction in both views. However, it
gives only about two thirds of the measured second neighbour, in both views. This shortfall, about 0.02 of the
amplitude of the leading strip, is similar in size to the excess of the far-side floor over a Gaussian footprint, so
it is likely the same effect.

The same quantities do not depend on the track angle in the view that stays at normal incidence.''',
         note="WS5 section 6 (coupling) and section 4 (R8); PLAN WS5 item 6 and audit section 5 'Couplings between "
              "strips'. Direct pulse 2.9-3.2 % (1.1-6.9 %), derivative-shaped, leading by 38-120 ns: "
              "results.json coupling.direct_pulse_pct_*, docs/detector_spec/stackup_3498A/capacitance/"
              "pulse_coupling_esl486.md; the technical report has it in app:capacitance. Far-side floor X 0.060-0.067 "
              "from a quarter pitch outward, Y 0.10, against 0.040 (X) and 0.068 (Y) for the Gaussian: "
              "hits_daq/REVIEW_COUPLING_2026-11-09.md Q1, results.json coupling.far_side_floor. R8: model with noise "
              "0.368/0.374 against data 0.374/0.377 for the first neighbour; second/first 0.105/0.163 against "
              "0.154/0.230, i.e. 0.68 and 0.71 of the data (results.json R8_kernel_overlay; ws5 README section 4). "
              "The R8 comparison used the ws_sps cache, whose second/first (0.154/0.230) is below this section's "
              "0.19/0.26 (final cache builder), so the result is quoted as a fraction. This paragraph softens 04:21-22 "
              "('the fractions of sec:kernel are what eq:sigma and the RC term produce'); the section 4 sentence can "
              "then shrink to 'There are no fitted couplings between strips' plus a pointer here. 'Likely the same "
              "effect' is WS5's reading, hedged."),
    dict(id='7', title='Sheet resistance instead of the askStephan box (D6)',
         start=r'\askStephan{Expected RC constant of the resistive strips through the insulator',
         end=r'match the design?}',
         new=r'''The spreading constant $D_{RC}$ is set by the sheet resistance $\rho_s$ of the resistive strips,
$D_{RC} = 1/(\rho_s c')$, where $c'$ is the capacitance per unit area between a resistive strip and the pads below it.
For the production insulator and the resistive strips as built, $D_{RC} = 1.39\times10^{-3}$\,mm$^2$/ns corresponds to
1\,M$\Omega/\square$~\cite{paperItr}. The values of $D_{RC}$ in \cref{tab:calib} therefore correspond to 2.0 to
6.3\,M$\Omega/\square$. They are one of three readings of the charge spread that the technical report gives for each
chamber. Paper~I quotes the sheet resistance of each chamber as the mean of the three readings. These means are
$4.0\pm1.0$ (A), $2.9\pm0.4$ (B), $2.8\pm1.0$ (C), $2.3\pm0.3$ (D) and
$5.6\pm0.7$\,M$\Omega/\square$ (E)~\cite{paperI,paperItr}.''',
         note="Dylan's decision D6: Paper I's per-chamber values (ledger line 111, decided 2026-12-18; WS5 corrected "
              "the stale ledger lines 204 and 231). Conversion 1.39e-3 mm2/ns at 1 MOhm/sq (5 %), TR "
              "T2_design_production.tex app:rhos; pass-1 D_RC give A 3.63, B 2.71, C 3.04, D 2.03, E 6.30 "
              "(results.json sheet_resistance). WS5's proposal also compared the mean (3.5 +- 0.7) with a probe value "
              "of 4.0 +- 0.7; I left that out, because Paper I (02_chambers.tex:168-176) says the charge spread is "
              "lower than the probe reading, by 0.77 on average. The D_RC-D_p trade in the Y view goes in section 4 "
              "(item 'Resistive spreading'), as WS5 proposes."),
    dict(id='8', title='Drop the sharing cartoon',
         start=r'\begin{figure}[tbp] \centering \includegraphics[width=0.7\linewidth]{sharing_cartoon}',
         end=r'\label{fig:sharing_cartoon} \end{figure}',
         new='',
         note="Audit section 3 (Figures) and lineage_figs/findings.md 11: the drawing is the retired delayed-copy "
              "kernel ('+ one-sample delay', c1 about 0.5), which CLAUDE.md forbids, and its panel (c) legend "
              "contradicts its line. The askDylan in the caption offers 'redraw, or drop in favour of panel (b) of "
              "fig:forward_model'. I chose the drop: panel (b) already shows the physical picture, and hunk 3 points "
              "to it. A redraw is the alternative; in that case reject this hunk and the reference in hunk 1 must "
              "come back. figures.toml and figures/sharing_cartoon.pdf are not touched."),
]
