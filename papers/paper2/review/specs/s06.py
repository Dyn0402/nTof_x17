TARGET = 'paper2/sections/06_hits_vs_waveforms.tex'
OUT = 'P2_S06_hits_vs_waveforms'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, Section 6 (hits against waveforms): update after the audit of 2026-12-21'
INTRO = ("These suggestions put chamber A's waveform fit on both footings (1.0 degree without the map of the drift direction, as Paper I "
         "cites it, and 0.7 degree with it, the second block that WS1 added to the tiers table), and fix the small "
         "errors the audit found: the one column where the two runs differ by 0.16 degree, W's steepness that is "
         "close to 0 but not 0, 'two thirds' that is 60 to 65 %, and the circular citation of the known angle. They "
         "also add the clause that the SPS rows carry the bench D_p. The field labels of the SPS rows (28.8 mm gap) "
         "are left alone because they depend on chamber E's gap, which is part of the pending decision D2.")
HUNKS = [
    dict(id='1', title='Chamber A: the waveform fit on both footings, the two runs, the reference error',
         start=r'''spread, to 1.2--1.3\textdegree, with no reference involved; the waveform fit reaches''',
         end=r'''the chamber's own resolution is in \cref{sec:floor}.''',
         new=r'''spread, to 1.2--1.3\textdegree, with no reference involved. Without the bow correction and without the map of
the drift direction, the waveform fit reaches 1.0\textdegree, with 96--97\,\% of the planes within 5\textdegree. The
map of the drift direction is the last step of the calibration chain (\cref{sec:calibration}), and it gives the angles
of~\cite{paperI}. With the map, the waveform fit reaches 0.7\textdegree{} (0.71--0.73\textdegree{} in X and
0.64--0.66\textdegree{} in Y), and the fraction of planes within 5\textdegree{} does not change. The two runs agree to
0.07\textdegree{} in every column, with one exception. The steepness of H2c in X is $-0.05$\textdegree{} in Run~1 and
$+0.11$\textdegree{} in Run~2. These widths include the error of the M3 reference. This error is about
0.05\textdegree, and it changes the widths by at most 2\,\%~\cite{paperI}. The resolution of the chamber itself is
discussed in \cref{sec:floor}.''',
         note="Three changes in one hunk (they share lines, so the review tool cannot split them). "
              "(a) D1, both footings: Paper I v5 04_angle.tex:83 cites Paper II for '1.0 deg without the map', so "
              "the 1.0 stays and is labelled; map numbers from WS1 results.json tiers_A_run{1,2}_{x,y}_W_map "
              "(0.71/0.64 Run 1, 0.73/0.66 Run 2, in5 96-97 %), the second block of tables/tiers.tex. "
              "'Map of the drift direction' is Paper I's name (paper1_v5 04_angle.tex:44, 05_gas.tex:39,64), used "
              "for the map step in Section 4 and in every Paper II review file and the tiers table. (b) Audit tiers_sps #8: H2c steep X is -0.05 (Run 1) against +0.11 "
              "(Run 2), 0.16 deg apart; every other column agrees within 0.07 (the map block within 0.02). "
              "(c) Audit resolution_floor #7: Paper I v5 04_angle.tex:53-56 (reference and scattering about "
              "0.05 deg, at most 2 %); the same clause is proposed for Section 7. Two semicolons split."),
    dict(id='2', title='Chamber A: the map applied to the hit tiers (optional)',
         old=r'''H2c gains because it never reads the angle off the slope of the hit ladder.''',
         new=r'''The hit chain and H2c are shown without the map of the drift direction. The map was fitted to the residuals of the waveform
fit, so it applies to the other two tiers only approximately. If we add the correction of the map to each plane of
H2c, its resolution becomes 0.9--1.0\textdegree, and its fraction of planes within 5\textdegree{} stays at
84--86\,\%, against 96--97\,\% for the waveform fit. The conclusion of this section therefore does not depend on the
map.

H2c gains because it never reads the angle off the slope of the hit ladder.''',
         note="WS1 open question 1 (tiers table: map on H0 and H2c too?). WS1 gave no recommendation; I chose to "
              "keep the table as WS1 regenerated it (map block for W only) and state the indicative numbers in "
              "the text, so the comparison stays fair. Source: WS1 results.json "
              "tiers_A_run{1,2}_{x,y}_H2c_plus_map_corr (s68 0.87/0.91 X, 0.99/1.00 Y; in5 84-86 %). Reject this "
              "hunk if you prefer the text to stay silent on it."),
    dict(id='3', title='SPS: W steepness close to 0, and the known angle is in Section 7.1',
         start=r'''so $v$ is set per row from the waveform fit at the stage angle: W's mean is therefore 0 by''',
         end=r'''shown in~\cite{paperI}.''',
         new=r'''so $v$ is set per row from the waveform fit at the stage angle. W's mean is therefore close to 0 by
construction. It is not exactly 0 (+0.05 to +0.08\textdegree{} in \cref{tab:tiers}), because $v$ is set from the median
$|w|$ of all planes, while the steepness is a median over the planes within 5\textdegree. Only the spread and the
tails of W are tested here. The accuracy of W at a known angle, with an independent $v$, is shown in
\cref{sec:knownangle}.''',
         note="Audit tiers_sps #13 (steep +0.05 to +0.08 in tables/tiers.tex; v_row from median |w_W|, "
              "make_ana_dag.py:35) and #6 / WS3 FIXES.md item 4: Paper II owns the known-angle result, so the "
              "citation of Paper I becomes a cross-reference to its own Section 7.1. The value 0.98 is not "
              "touched here."),
    dict(id='4', title='SPS: the rows carry the bench D_p',
         old=r'''against 1.0--1.1\textdegree{} for W.''',
         new=r'''against 1.0--1.1\textdegree{} for W. These rows were fitted with the bench value of $D_p$ of chamber~E
(\cref{sec:traps}). With the Magboltz value of the gas, the slope of W rises by 1.6\,\% at 191\,V/cm and by
0.65\,\% at 243\,V/cm. The velocity of the row would rise by as much, and the hit line would then read about 0.15 to
0.35\textdegree{} less steep.''',
         note="Audit tiers_sps #11 and AUDIT §4 'SPS rows': one clause on the bench D_p. Slope changes: "
              "hits_daq/SPS_EXCESS_2026-11-18.md correction box (Dp refit, Y slope +1.6 % at d550, +0.65 % at "
              "d700), also 04_forward_model.tex:110. The 0.15-0.35 deg is arithmetic: 1.6 % and 0.65 % of tan 25.4 deg give 0.36 and 0.14 deg (the audit "
              "rounded to 'up to 0.4'). This is the CO2 bench D_p, not WS4's CF4 rerun, so it does not wait for WS4. "
              "Field labels as in tables/tiers.tex (28.8 mm gap)."),
    dict(id='5', title='SPS: 60 to 65 % of the planes have far hits',
         old=r'''Two thirds of the beam planes contain''',
         new=r'''Between 60 and 65\,\% of the beam planes contain''',
         note="Audit tiers_sps #9: hits_daq/results/sps_outliers.json planes_with_far_hit 0.604-0.647; Paper III "
              "and SPS_EXCESS_2026-11-18.md say 60 to 65 %."),
    dict(id='6', title='SPS: the robust line with the gas D_p',
         old=r'''or a robust line, reads 3 to
5\,\% steep in slope, as the bench law predicts''',
         new=r'''or a robust line, reads 3 to
5\,\% steep in slope (about 3\,\% with the Magboltz value of $D_p$), as the bench law predicts''',
         note="Consequence of hunk 4 for the same rows: sps_outliers.json dx4 1.050 (d550) and 1.035 (d700) "
              "divided by the slope change 1.016 and 1.0065 give 1.033 and 1.028 (audit tiers_sps #11). Both stay "
              "inside the bench law 1.03-1.05 of Paper III. Reject together with hunk 4 if the D_p clause is not "
              "wanted."),
    dict(id='7', title='Table 2, caption: how W is converted in each block',
         start=r'''strip). W: the forward model fitted to the sampled waveforms.''',
         end=r'''stage angle, so W's steep is 0 by construction.}''',
         subs=[(r'''strip). W: the forward model fitted to the sampled waveforms.''',
                r'''strip). W: the forward model fitted to the sampled waveforms. In the first block of chamber~A, W is
  converted with \cref{eq:tan} alone, without the bow correction and without the map of the drift direction. The second
  block gives W with the map of the drift direction, which is the angle of~\cite{paperI}. The hit chain and H2c have no map, so their
  columns are empty there.'''),
               (r'''so W's steep is 0 by construction.}''', r'''so W's steep is close to 0 by construction.}''')],
         note="WS1 step 3 (caption text proposed in its README) and audit tiers_sps #7/#13. The W conversion of "
              "the first block is tiers.py: (1e3 w - w0)/(k_w v), no bow and no map. tables/tiers.tex itself was "
              "regenerated by WS1 and is not touched."),
    dict(id='8', title='Section state',
         start=r'''\sectionstate{partial}{2026-11-18: W's tail at SPS''',
         end=r'''\texttt{hits\_daq/DAG\_SCORES\_2026-11-13.md})}''',
         subs=[(r'''\texttt{hits\_daq/DAG\_SCORES\_2026-11-13.md})}''',
                r'''\texttt{hits\_daq/DAG\_SCORES\_2026-11-13.md}). 2026-12-21: map block for chamber~A W (\texttt{hits\_daq/tiers\_map1.py}, WS1); text on both footings; open: SPS field labels on E's gap (D2), the in5 split by far hits has no committed script (audit R10)}''')],
         note="Records the update and the two open items in the section state."),
]
