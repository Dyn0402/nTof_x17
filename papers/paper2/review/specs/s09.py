TARGET = 'paper2/sections/09_fleet_outlook.tex'
OUT = 'P2_S09_fleet_outlook'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, Section 7 (performance on five chambers): update after the audit of 2026-12-21'
INTRO = ("These suggestions put Section 7 on both footings (D1): the fleet table gets a map column, which gives the same "
         "numbers as Paper I, and a bow-only column on the same tracks. Chamber A carries the text (D3). The angle, "
         "gain and drift-field statements are requoted from the map products, and the gain statement, which was "
         "wrong for chamber A, is corrected. The fleet figure text follows the rebuilt figure. In Section 7.1 only "
         "the fixes that do not touch the 0.98 are made (tan range, gas, 190 V/cm). The outlook states that the "
         "joint two-track fit is in production, adds the pillars and the Y variation across a board as limits, and "
         "replaces the to-be-written box.")
HUNKS = [
    dict(id='1', title='Section state',
         start=r'''\sectionstate{partial}{first prose draft 2026-11-18.''',
         end=r'''Open: R10 (cost table).}''',
         new=r'''\sectionstate{partial}{first prose draft 2026-11-18. 2026-12-21 update (WS1): tab:fleet from \texttt{papers/paper1\_v2/figs/out/angle\_resolution\_v2.json} (map and bow only, same tracks; recomputed in \texttt{update\_2026-12-21/ws1\_angles/confirm\_fleet.py}); fleet figure \texttt{ws1\_angles/fleet\_map1.py}; angle, gain and field statements \texttt{ws1\_angles/sec7\_map.py}. Open: R10 (cost table); 7.1 ratio and its uncertainty wait for D2 and WS4.}''',
         note="Audit resolution_floor #2: the source of the table moves from PASS1_RESOLUTION_2026-10-31.md to "
              "Paper I's json (both footings are in it)."),
    dict(id='2', title='Fleet resolution: both footings, chamber A first',
         start=r'''\Cref{tab:fleet} gives the angle resolution of each on its long run''',
         end=r'''chamber~E, whose amplification is not uniform, 2.1 to 2.4\textdegree{}~\cite{paperI}.''',
         new=r'''\Cref{tab:fleet} gives the angle resolution of each chamber for tracks in the interior of the active area. It
gives two values per view, on the same tracks. The first value uses the map of the drift direction, which is the last
step of the calibration chain and gives the angles of~\cite{paperI}. The second value uses the bow correction
alone. As in~\cite{paperI}, chamber~A is the main chamber of this paper, and the other four support it. With the map,
chamber~A reaches 0.76\textdegree{} in X and 0.69\textdegree{} in Y. With the bow correction alone it reaches 0.99 and
0.90\textdegree. Chamber~B, the second uniform chamber, reaches 0.80 and 0.90\textdegree{} with the map. Chambers C
and D, which discharge, reach 1.03 to 1.35\textdegree{} with the map. Chamber~E, whose amplification is not uniform,
has no map and reaches 2.0 to 2.3\textdegree~\cite{paperI}.''',
         note="D1 and D3. Numbers: WS1 results.json fleet_{A..E}_{x,y}_map and _bow_same_tracks, identical to Paper "
              "I v5 11_conclusions.tex:26 and 04_angle.tex:49-51,75-76 (recomputed to 1e-9 by confirm_fleet.py). "
              "'On its long run' moves to the caption, since chamber A is Runs 1 and 2. E has no map (TR "
              "T7_further_detail.tex:15-17), so its value is the bow-only value on the tracks Paper I keeps."),
    dict(id='3', title='Reference error; resolution against angle, gain and drift field (chamber A)',
         start=r'''These widths include the error of the reference angle. Up to the 20\textdegree{} the reference reaches''',
         end=r'''within 0.87 to 1.00\textdegree{} on chamber~A for drift fields from 166 to 366\,V/cm.''',
         new=r'''These widths include the error of the reference angle. This error is about 0.05\textdegree, and it changes the
widths by at most 2\,\%~\cite{paperI}.

On chamber~A the resolution depends little on the track angle, on the gain and on the drift field. Between $-16$ and
$+16$\textdegree{} the resolution stays between 0.65 and 0.85\textdegree. In the outer 4\textdegree{} of the
$\pm20$\textdegree{} that the reference reaches, it rises to 0.8--1.1\textdegree, and each bin there holds only 50 to
340 tracks. When the amplification voltage is raised from 425 to 490\,V, the charge of a track grows by a factor of
13~\cite{paperItr}. Up to 505\,V the resolution nevertheless stays within 0.68--0.81\textdegree{} in X and
0.62--0.74\textdegree{} in Y. It worsens only from 510\,V, where nearly every track has a saturated strip, and reaches
0.86--1.09\textdegree{} there. Over the scan of the drift field, from 177 to 390\,V/cm, the resolution stays within
0.68--0.78\textdegree{} in X and 0.66--0.80\textdegree{} in Y~\cite{paperItr}. We give each drift field as the drift
voltage divided by the measured gap of the chamber, which is 28.19\,mm for chamber~A~\cite{paperI}.''',
         note="WS1 step 6 (sec7_map.py), all on the map footing. Angle: angle_dep_A_map_within16 (X 0.66-0.84, Y "
              "0.65-0.79) and _outer4 (X 0.81-1.07, Y 0.90-0.96). Paper I 04_angle.tex:60 says 0.9-1.1 in the outer "
              "4 deg, but one X bin is 0.81 (WS1 open question 5, for Paper I's owner). 'Within 0.15 deg on A, B "
              "and D' is dropped: D has no map numbers. Gain: gain_scan_A_map_425_505 and _510_525; the factor 13 "
              "is between 425 and 490 V (TR T7_further_detail.tex:341-343), not up to 505 V. 'Degrades by 30 to "
              "50 %' was wrong for A (audit §3); the B and D gain scans exist only on the bow footing and are "
              "dropped (WS1). Field: field_scan_A_map; WS1's recommended convention, the measured gap (Paper I "
              "05_gas.tex:43,50, 28.19 mm; TR T4:51-54), so 166-366 becomes 177-390 V/cm. TR T4:37 still says "
              "167-367 and should follow (TR owner). Note: the pass velocity of A uses 28.08 mm "
              "(rerun/calib/physics_inputs.json, WS5); the two agree within Paper I's 0.19 mm, but the Section 4 "
              "text should not quote a different gap for A without saying why. Bow-only values of the scans are "
              "left out to keep the paragraph readable (they are in WS1 results.json). Reference error: Paper I "
              "04_angle.tex:53-56."),
    dict(id='4', title='Table 3, caption',
         start=r'''\caption{Angle resolution $s_{68}$ of the waveform fit against the reference, per view, on each chamber's long run''',
         end=r'''(interior of the active area; the widths include the reference's error). Chamber~D: half of the X view.}''',
         new=r'''\caption{Angle resolution $s_{68}$ of the waveform fit against the reference, per view, for tracks in the
  interior of the active area. \emph{Map}: with the map of the drift direction, cross-validated in blocks of time, as
  in~\cite{paperI}. \emph{Bow only}: with the bow correction alone, on the same tracks. Chamber~A: Runs 1 and 2
  of~\cite{paperI}. Chambers B to E: their long runs. On chamber~C, the tracks whose charge column reaches the end of
  the depth grid of the fit are kept with a rescaled angle. On chambers D and E these tracks are left
  out~\cite{paperItr}. Chamber~D: the X view only on the half of the board that its map covers. Chamber~E has no map.
  The widths include the error of the reference, which is about 0.05\textdegree.}''',
         note="WS1 recommendation (open question 3): bow-only column on the same tracks as the map column, so the "
              "columns differ only by the map. Railed tracks: TR T7_further_detail.tex:9-14 (C rescaled, D 6-17 %, "
              "E 8-9 % left out). D's X map covers x >= 200 mm (TR T7:15), which is the old 'half of the X view'."),
    dict(id='5', title='Table 3: map and bow-only columns',
         start=r'''\begin{tabular}{@{}lcc@{}}''',
         end=r'''E & 2.41 & 2.08 \\''',
         new=r'''\begin{tabular}{@{}lcccc@{}}
    \toprule
    & \multicolumn{2}{c}{X [\textdegree]} & \multicolumn{2}{c}{Y [\textdegree]} \\
    \cmidrule(lr){2-3}\cmidrule(l){4-5}
    chamber & map & bow only & map & bow only \\
    \midrule
    A & 0.76 & 0.99 & 0.69 & 0.90 \\
    B & 0.80 & 1.04 & 0.90 & 1.13 \\
    C & 1.08 & 1.26 & 1.35 & 1.51 \\
    D & 1.03 & 1.18 & 1.15 & 1.36 \\
    E & --   & 2.33 & --   & 2.02 \\''',
         note="WS1 results.json fleet_*_map and fleet_*_bow_same_tracks (statistical errors 0.005 deg on A to 0.06 "
              "on E). Changes in the bow-only values against the 11-18 table: B X 1.05 -> 1.04 (1.0448, WS1; the TR "
              "T7:5 also prints 1.05 and should follow), D 1.23/1.46 -> 1.18/1.36 and E 2.41/2.08 -> 2.33/2.02 "
              "because the railed tracks are now left out, as in Paper I. E's map cell is empty because E has no "
              "map. Paper I quotes 2.33/2.02 as E's result."),
    dict(id='6', title='Fleet figure: text on the rebuilt figure',
         start=r'''\Cref{fig:fleet} compares the waveform fit with the hit chain that was in production before it''',
         end=r'''within 5\,mm of the reference is the same within 1 to 5 points.''',
         new=r'''\Cref{fig:fleet} compares the waveform fit with the hit chain that was in production before it, on the same events
of the five chambers. The angle scale of the hit line is calibrated on the reference per run, and the waveform fit
uses the map of the drift direction. In this comparison both have the mean dependence of the residual on angle and
position removed, and $s_{68}$ is taken over the residuals within 5\textdegree. The hit line then has a resolution of
2.0 to 2.6\textdegree, and 2.0 to 2.3\textdegree{} on the uniform chambers A and B. The waveform fit has a resolution
of 0.65 to 1.53\textdegree. The position at the mesh has a core width of 500 to 805\,\textmu m from the hits and 430
to 620\,\textmu m from the waveforms. Both widths are dominated by the scattering of the muon in the reference
tracker~\cite{paperI}. The efficiency within 5\,mm of the reference is the same for the two methods within 0.3 points
on chambers A and B. On chambers C, D and E the efficiency of the waveform fit is 2 to 5 points higher.''',
         note="WS1 step 2 (fleet_map1.py, results/fleet_map1.json; the figure is already installed as "
              "figures/fleet.pdf). H0 2.03-2.57 (A and B 2.03-2.27), W 0.65-1.53, position H0 497-804 um (was "
              "'550', audit), W 428-619 um, efficiency W - H0: A +0.1, B -0.3, C +1.8, D +4.0, E +4.6 points. "
              "'Which is why these values are below those of tab:fleet' is dropped (WS1, audit lineage_figs #6). "
              "The convention sentence is WS1's proposed wording, split in two."),
    dict(id='7', title='Fleet figure, caption',
         old=r'''\caption{Five chambers, the same events: angle resolution, position resolution and efficiency of the hit chain
  (angle scale calibrated on the reference per run) and of the waveform fit.}''',
         new=r'''\caption{Five chambers, the same events: (a) angle resolution, (b) core width of the position residual at the
  mesh and (c) efficiency within 5\,mm of the reference, for the hit chain (grey, with its angle scale calibrated on
  the reference per run) and for the waveform fit (blue, with the map of the drift direction). Dark bars: X view. Light
  bars: Y view. On chambers D and E the tracks whose charge column reaches the end of the depth grid are left out of
  both.}''',
         note="Describes the rebuilt figure panel by panel and colour by colour (figures/fleet.pdf = "
              "ws1_angles/figures/fleet_map1.pdf, chambers named A to E). Railed D/E tracks are left out of both "
              "arms (WS1 step 2, figures.toml fig.fleet note)."),
    dict(id='8', title='Known angle: the field cut, the gas of the 13 settings, the tan range',
         start=r'''The fit gives $w$, and the angle needs the drift velocity; it is taken from the''',
         end=r'''that is $0.98\pm0.03$ of the stage value (\cref{fig:known_angle}).''',
         new=r'''The fit gives $w$, and the angle needs the drift velocity. The drift velocity is taken from the duration of the
charge column. The column is inside the 64-sample window for drift fields of about 180\,V/cm and above, and we use
the settings at 190\,V/cm and above. Thirteen settings satisfy this. Five of them were taken in
Ar/CF$_4$/iC$_4$H$_{10}$ (88/10/2), and eight during the change from the CO$_2$ mixture to the CF$_4$ mixture. On
these 13 settings the reconstructed $|\tan\theta|$ is 0.442 to 0.495, that is $0.98\pm0.03$ of the stage value
(\cref{fig:known_angle}).''',
         note="WS3 FIXES.md items 1-3 only; the 0.98 +- 0.03 is NOT changed (D2 undecided). Tan range: "
              "rerun/paper1_spsfigs/results/known_angle.json, the 13 rows >= 190 V/cm read 0.442-0.495 (0.467 was "
              "run63 d525 at 182 V/cm, not one of the 13). Gas: 5 rows in 88/10/2 (run62 d600/d700, run63 "
              "d575/d625/d675) and 8 rows of run 60 during the change (Paper I A3_beam_test.tex:15 for 88/10/2). "
              "Cut: tan_known.py keeps E >= 190; the column fits from about 180, so both are stated. PENDING for "
              "D2 and WS4: the value of the ratio and the kind of its error (rms 0.03 against 0.009 for the mean), "
              "the two gas groups given separately, the gap of E (28.8 vs 28.6 +- 0.5 mm) and a sentence on which "
              "angle scale (k_w) enters the beam tangent."),
    dict(id='9', title='Outlook: the joint two-track fit is in production',
         old=r'''The model fits one straight track per window. Two tracks in the same chamber are reconstructed when their windows separate~\cite{paperI}; a joint fit of two tracks to one window exists and is not in production.''',
         new=r'''The model fits one straight track per window. When two particles cross a chamber together, they are
reconstructed as two tracks when their windows separate. When the two tracks merge in the projection of one view, a
joint fit of two tracks to that window offers the merged charge a second track, if the charge of the other view
supports it. This joint fit is part of the bench reconstruction of~\cite{paperI}. On a fixed set of 195 merged events
it raises the detection of the muon from 41 to 54\,\%~\cite{paperI}.''',
         note="Audit §3 and crosspaper findings (P2 09:74): Paper I v5 07_*.tex:40-43 (195 merged events, 41 -> 54 "
              "%); Paper I's chamber A tables come from the two-track re-pass; docs/PARAMETERS.md §4 "
              "(split_corrob 'charge' on the bench from 2026-11-02). The development of the fit is parked in TR "
              "T6 ('companion paper II, this report, or cut'), so this text only states that it is used."),
    dict(id='10', title='Outlook: the limits (depth bins, pillars, Y variation across a board)',
         start=r'''The depth bins of one sample bias tracks steeper than 25\textdegree{} (\cref{sec:floor}).''',
         end=r'''waveforms, not a measurement with such a front end.''',
         new=r'''The depth bins of one sample bias tracks steeper than about 30\textdegree{} (\cref{sec:floor}). The X view's
asymmetry is not modelled (\cref{sec:traps}). The model assumes that the charge is collected uniformly over the
board. However, the pillars that hold the mesh, on a triangular lattice with a spacing of 4.49\,mm, shadow 4 to
10\,\% of the area and widen the distribution of the angle (\cref{sec:floor}). The model also uses one $D_{RC}$ per
chamber. With the map of the drift direction applied, the resolution of the Y view on clean tracks rises across the board from 0.50 to
0.68\textdegree{} on chamber~A and from 0.55 to 0.74\textdegree{} on chamber~B. This variation does not follow the
variation of $D_{RC}$ measured over the board of chamber~A, and we have not identified its cause. The slow part of
the resistive spreading outlasts the readout window, so its constants are bounds. Finally, the comparison with a
hit-based front end in \cref{sec:tiers} is an emulation on the sampled waveforms, not a measurement with such a front
end.''',
         note="Depth bins: audit resolution_floor #14/#15 (-0.08 deg at 25 deg is within its error; the bias is "
              "significant from 30 deg); the Section 5 text should say the same. Pillars: ledger §0 "
              "(DECISIONS_LEDGER_2026-12-17.md:62-63, triangular 4.49-4.50 mm, 4-10 % of the area) and audit "
              "new_physics #9 (0.16-0.28 deg in quadrature on A and B); the cross-reference assumes the Section 5 "
              "rewrite (WS2) names the pillar term, so no WS2 number is quoted here. Y across the board: audit "
              "new_physics #14, audit_2026-12-21/new_physics/remainder_maps_followup.log:15 (A Y vs x quintiles "
              "0.50-0.68, chi2 179/4) and :33 (B Y vs y 0.55-0.74, chi2 123/4); the D_RC cells of A "
              "(sheet_resistance_2026-12-16/d_map.txt) vary 10-13 % rms in another pattern. That D_RC map is not "
              "in any paper; drop the 'does not follow' clause if you prefer not to cite an internal map."),
    dict(id='11', title='Outlook: replace the to-be-written box',
         old=r'''\tbw{Outlook, two or three sentences: calibration in situ at n\_TOF (no reference tracker: what replaces $k_w$),
chamber~C on its own bundle (C3).}''',
         new=r'''The calibration chain of \cref{sec:calibration} uses the reference tracker for the alignment and for the angle
constants ($w_0$, $k_w$, the bow and the map of the drift direction). Every other constant comes from the chamber's own data. In a
setup without a reference tracker, the angle constants must therefore be carried over from a bench calibration of
the same chamber. Two of the limits above can be reduced within the method, on the existing data. A finer grid of
depth bins removes most of the bias of steep tracks in the simulation (\cref{sec:floor}). On the bench data, where
the tracks are within 20\textdegree, it improves the resolution by 1 to 3\,\% on three of the five chambers, but it
has not been applied to steep tracks. The pillars and a map of $D_{RC}$ can also be added to the response of the
model.''',
         note="Outlook kept to the method: the brief forbids n_TOF content (Paper I first), so the in-situ "
              "calibration at n_TOF (kappa from the A-C cosmic lines, docs/PARAMETERS.md:156) is NOT written; "
              "Dylan may want it later. C3 ('chamber C on its own bundle') is dropped: pass 1 calibrated every "
              "chamber from nothing on its own bundle (PASS1_STATUS_2026-10-30.md). Finer grid on bench data: "
              "rerun/model_audit/followups/fc_sigma0_trade/REPORT.md:64 (20 ns bins: s68 -1 to -3 % on det2/3/4, "
              "neutral on det6/7, i.e. B, A, E improve and C, D do not; not tested on steep tracks). The "
              "sentence on carrying the constants over deliberately does not claim that k_w transfers: that is "
              "the D2 question."),
    dict(id='12', title='Figure of the rotated chamber: the new drawing',
         old=r'''  \includegraphics[width=0.6\linewidth]{known_angle_geometry}
  \caption{Chamber E turned by 25.4\textdegree{} in the SPS H4 beam.}''',
         new=r'''  \includegraphics[width=\linewidth]{known_angle_geometry}
  \caption{Chamber E turned by 25.4\textdegree{} on the stage in the SPS H4 beam. (a) Seen along the axis of the
stage: the beam crosses the drift gap $g$ at 25.4\textdegree{} to the normal of the chamber. The electrons of the charge
column drift normal to the mesh, so the column lands on the Y strips over a length $g\tan\theta$. The X view is not
inclined. (b) The Y strips see the landing position move at the rate $w$ for the column duration $T$.}''',
         note="The old figure was a zero-suppressed Y-view bar chart, not a geometry (lineage audit finding 12). "
              "The new drawing is papers/paper2/figs/make_known_angle_geometry.py; it is drawn full width, so it "
              "is included at \\linewidth (at 0.6 the text on it is about 6 pt). After accepting, run "
              "make_figures.py --only known_angle_geometry, which writes the PDF and deletes the old PNG. Only "
              "the stage angle is on the drawing; the ratio and the gap wait for D2."),
]
