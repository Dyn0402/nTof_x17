TARGET = 'paper2/sections/05_physics_floor.tex'
OUT = 'P2_S05_physics_floor'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, Section 5 (how far from the physics floor): update of 2026-12-21'
INTRO = ("Section 5 moves to the map angles (D1) with the numbers of WS2 (rerun/paper1_floor/UPDATE_2026-12-21.md, "
         "update_2026-12-21/results.json block paper_numbers). The measured resolution becomes about two times the "
         "floor, the budget is given in both views for chambers A and B, and the pillars become a named term of the "
         "remainder. The sub-pitch dependence of the X view of chamber A is stated, with the result that the imaging "
         "footprint of the resistive strips does not explain it. The depth-bin paragraph gets the audit's two "
         "corrections. Four WS2 open questions are answered with defaults, each flagged in its hunk note.")
HUNKS = [
    dict(id='1', title='The floor simulation: what it contains, and that it has no pillars',
         start=r'''What limits the angle once the bias is gone? An electron-by-electron simulation''',
         end=r'''gives the resolution a perfect
model would reach (\cref{fig:toy_floor}).''',
         new=r'''What limits the angle once the bias is gone? To answer this question we simulate the chamber electron by
electron. The simulation contains the cluster sizes and the ranges of the $\delta$ rays, the measured transverse
diffusion and the longitudinal diffusion from Magboltz, the Polya fluctuation of the gain, a Gaussian prompt footprint
of 0.24\,mm, the measured pulse response, the sampling, the noise and the ceiling of the ADC. It does not contain the
pillars of the amplification gap. We fit the simulated events with the production estimator and with the
simulation's own mean model. This gives the resolution that a perfect model would reach (\cref{fig:toy_floor}).''',
         note="Audit resolution_floor #13 (floor_toy.py:68-76: transverse D_p from the calibration bundle, D_L from "
              "Magboltz) and lineage_figs #10 (the toy's footprint is a Gaussian of sigma0 = 0.238 mm, not 'the measured "
              "footprint'). 'No pillars': audit §4 ('the simulation with every known effect' has no pillars), "
              "WS2 UPDATE table row 05:3-5. The long parenthesis becomes a sentence."),
    dict(id='2', title='Transverse diffusion sets the floor; sigma0 = 0.30 does not change it',
         old=r'''Transverse diffusion sets it: without diffusion the simulated resolution is below
0.1\textdegree{} up to 35\textdegree, and the electronics noise alone gives at most 0.03\textdegree.''',
         new=r'''Transverse diffusion sets this floor. Without diffusion the simulated resolution is below
0.1\textdegree{} up to 35\textdegree, and the electronics noise alone gives at most 0.03\textdegree. The prompt
footprint does not set the floor either. With the footprint used in the fit, $\sigma_0 = 0.30$\,mm
(\cref{sec:calibration}), instead of 0.24\,mm, the floor is the same, 0.34\textdegree{} on chamber~A and
0.33\textdegree{} on chamber~B.''',
         note="WS2 results.json paper_numbers floor_sigma0_030 (A 0.341, B 0.333) against floor_exact (A 0.342, "
              "B 0.334). The sentence quotes only the production value 0.30 mm, not its range, so the D5 switch "
              "(section 4, step 3) stays a single phrase in section 4. The colon is split."),
    dict(id='3', title='The measured resolution: about two times the floor (map), three times (bow only)',
         old=r'''The measured resolution of chamber~A, 0.99\textdegree{} (X) and 0.90\textdegree{} (Y), is about three times this
floor and flat in angle up to the 20\textdegree{} the reference tracker reaches.''',
         new=r'''With the map of the drift direction (\cref{sec:calibration}), the measured resolution of chamber~A is
0.76\textdegree{} in X and 0.69\textdegree{} in Y (\cref{sec:fleet}). This is about two times the floor. With the bow
correction alone, the measured resolution is 0.99\textdegree{} and 0.90\textdegree, about three times the floor.
Within $\pm16$\textdegree{} the measured resolution changes little with the angle of the track (\cref{sec:fleet}).''',
         note="D1 (map headline, bow only beside it). 0.76/0.69 and 0.99/0.90: WS1 results.json fleet_A, as in "
              "Section 7 and Paper I. Ratio 0.76/0.342 = 2.2, 0.69/0.342 = 2.0 (WS2 paper_numbers floor_exact); "
              "Paper I v5 04_angle.tex:84 says '1.5 to 2 times'. 'Flat up to 20 deg' becomes Paper I's statement, "
              "which Section 7 gives in full (0.65-0.85 within ±16, 0.8-1.1 in the outer 4 deg; WS1 sec7_map.py)."),
    dict(id='4', title='The budget: on the map angles, both views, chambers A and B',
         start=r'''The difference was taken apart on
the calibration runs''',
         end=r'''and the difference in quadrature is 0.69 and 0.54\textdegree.''',
         new=r'''We take this difference apart on two runs of each of chambers A and B (Runs 1 and 2 for chamber~A), with the
angles of the map of the drift direction. In this budget the mean dependence of the residual on the angle is
removed, and $s_{68}$ is taken over the residuals within 5\textdegree. Chamber~A then measures 0.69 to
0.71\textdegree{} in X and 0.61 to 0.62\textdegree{} in Y, and chamber~B measures 0.70 to 0.72\textdegree{} in X and
0.75 to 0.78\textdegree{} in Y. The ratio to the floor is 1.8 to 2.3. Chambers C and D are not in the budget, because
they have too few clean events where they have a map. Chamber~C has a saturated strip on 92\,\% of its tracks, which
leaves 213 clean events, and chamber~D has 65 clean events in the half of its X view that its map covers.''',
         note="WS2 paper_numbers measured_{A,B}_{X,Y} (calibration row, headline row; for A these are Runs 1 and 2, "
              "rerun/paper1_floor/floorlib.py CALIB/HEADLINE) and ratio_measured_to_floor (1.78-2.33). DEFAULT "
              "(WS2 question): only chambers A and B are quoted, with the reason (UPDATE 'Results': C 92 % saturated, "
              "213 clean; D 65 clean events in the mapped half of X). Chamber E has no map (section 4). The old "
              "40 mm-cell numbers (0.81/0.73, 0.69/0.54) are replaced, not kept beside: on the same events they give "
              "A 0.80/0.71 (budget old_same_events)."),
    dict(id='5', title='What the difference is not',
         start=r'''It is not the reference (no dependence
on the reference's $\chi^2$)''',
         end=r'''and not a non-linearity in angle (at most
2\,\%).''',
         new=r'''The difference is not the reference, whose error is about 0.05\textdegree~\cite{paperI}. It is not a cause
common to the two views, since their residuals correlate by at most 0.03. It is not a mean bias that varies with the
position on a scale finer than the map, since such a bias is at most 0.045\textdegree{} rms. This test sees only a
mean bias, however. It does not see a spread that varies with the position, such as the shadow of the pillars
discussed below. Finally, the difference is not a non-linearity in angle, which is at most 0.07\textdegree{} rms.''',
         note="WS2 budget A/B rows: xy_corr |r| <= 0.03, fine_rms <= 0.045 (split-half, 1.56 mm cells), nonlin_rms "
              "0.019-0.067 (results.json budget.*.nonlin_rms). Audit resolution_floor #10: the fine-structure test "
              "sees a mean bias only, not a position-dependent spread. The reference argument uses Paper I's 0.05 deg "
              "(04_angle.tex:53-56), which the remainder below also subtracts; the 10-31 test on the reference chi2 "
              "was not repeated on the map angles."),
    dict(id='6', title='Event conditions and the remainder on clean events, both views',
         start=r'''Saturated planes, the brightest events and events with a second particle account for 12 to 37\,\% of it''',
         end=r'''in the X view of chambers A, B and D.''',
         new='\n' + r'''Saturated planes, the brightest events and events with a second particle account for 12 to 39\,\% of the
squared difference on chambers A and B. We call clean the events that pass these three cuts. A clean event has no
saturated strip, an amplitude between the 10th and the 80th percentile, and one track with no noisy strip. On clean events, the remainder
is what is left after the simulation and the reference are subtracted in quadrature. In the X view it is 0.48 to
0.53\textdegree{} on chambers A and B. The Y view carries a remainder too, of 0.3 to 0.6\textdegree. We give the Y
remainder as a range because the simulation is of the X view. Fitted as a Y view, the simulation gives an upper
estimate of the floor of Y, so the remainder against it is a lower estimate (0.3\textdegree{} on chamber~A). The
remainder against the floor of the exact model is the upper end (0.6\textdegree{} on chamber~B).''',
         note="WS2 budget shares_of_U2 (sat + amp + topo: 0.12-0.39 on the A and B rows), ladder cuts from "
              "rerun/paper1_floor/analyze.py:13-14,89 (amplitude ranks 10-80 %, one track, no noise band). "
              "remainder_clean_X 0.48-0.53; remainder_clean_Y lower A 0.29-0.32 / B 0.45-0.50, upper A 0.45-0.47 / "
              "B 0.59-0.63. DEFAULT (WS2 question 1): X is the headline number, Y is a range with its reason. "
              "Removes the 'X view only' claim (audit resolution_floor #11). D is no longer quoted (no clean events "
              "on the map)."),
    dict(id='7', title='How the remainder behaves; the bootstrap share is dropped',
         start=r'''It is
present at normal incidence, the fit partly sees it''',
         end=r'''that
is larger in the data than in the simulation.''',
         new=r'''The remainder is present at normal incidence. There the measured resolution of chambers A and B is 0.45 to
0.57\textdegree, against 0.33 to 0.40\textdegree{} in the simulation. The fit partly sees the remainder on chamber~A
and in the Y views. Keeping the best quarter of the events in $\chi^2$ removes 24 to 41\,\% of the variance in the
data, against 13 to 16\,\% in the simulation. On the X view of chamber~B it does not (6 to 9\,\% against 19\,\%). The
$\chi^2$ per degree of freedom of the data is 4 to 15 times that of the simulation, and it grows with the charge. The
remainder therefore behaves as an event-to-event fluctuation of the charge pattern that is larger in the data than in
the simulation.''',
         note="WS2 UPDATE 'The rest of the 10-31 characterisation holds': constant term of the angle form 0.45-0.57 "
              "(A X 0.48-0.53, A Y 0.45-0.48, B 0.53-0.57) against 0.33-0.40 in the toy; best chi2 quarter A X "
              "24-25 % vs 15 %, Y views 25-41 % vs 13-16 %, B X 6-9 % vs 19 % (budget chi2_select_share_*). The "
              "chi2/dof ratio does not depend on the angle conversion and is kept. DEFAULT (WS2 question 2): the "
              "bootstrap sentence (1.5-2 times, 59 +- 10 %) is dropped. It was measured with the 40 mm cells, was not "
              "recomputed, and the argument does not need it; reject this hunk to keep it with that caveat."),
    dict(id='8', title='The pillars as a named term, the sub-pitch result, what is not identified',
         old=r'''Which part of the signal carries it is not identified; it is bounded
and characterised, not explained.''',
         new='\n' + r'''One part of the remainder comes from the pillars of the amplification gap. The pillars hold the mesh, and they
sit on a triangular lattice with a spacing of 4.49\,mm. The electrons that land on a pillar are lost, which removes 4
to 10\,\% of the charge of a track. We added the pillars to the simulation with the effective diameter measured on
each chamber, 1.25\,mm on chamber~A and 1.43\,mm on chamber~B. The pillars then add 0.23\textdegree{} in quadrature
on chamber~A and 0.27\textdegree{} on chamber~B. Over the range of effective diameters allowed by the data, 1.0 to
1.5\,mm, they add 0.15 to 0.29\textdegree. The data agree with the simulation. The tracks that pass close to pillars
have a wider distribution of the angle than the tracks that avoid them, by about the amount the simulation predicts.
The pillars are therefore about a quarter of the squared remainder in X (18 to 28\,\%), and 0.43 to
0.48\textdegree{} remain in X after them.

The X resolution of chamber~A also depends on where the track crosses the mesh within one strip pitch. For clean
tracks within 8.5\textdegree{} of the normal it varies from 0.57 to 0.71\textdegree{} over six bins of this position
($\chi^2$ of 41 for 5 degrees of freedom). The Y view of chamber~A and the X view of chamber~B do not show this
dependence. A footprint that is not a Gaussian could produce it, and on X the prompt footprint is the image of the
resistive strips on the pads (\cref{sec:kernel}). However, in the simulation the image of the resistive strips as
built, fitted with the Gaussian footprint of the model, gives at most about a quarter of the measured variation. This
is at the level of the simulation's own fluctuation. The image of the resistive strips is therefore not the cause of
the dependence, and the cause is not known. On average, the image of the resistive strips does cost 0.08 to
0.22\textdegree{} in quadrature in X, depending on where the resistive strips lie relative to the pads. This is a term of the X view only, so it cannot
account for a remainder of similar size in Y. We have not identified the rest of the remainder.''',
         note="WS2 paper_numbers pillar_term_toy (A 0.228, B 0.275 deg in quadrature; bracket 0.15-0.29), "
              "pillar_term_measured vs toy_same_estimator (A X 0.040 +- 0.014 vs 0.047, B X 0.057 +- 0.019 vs 0.076 "
              "deg2; A Y 0.044, B Y 0.108), pillar_share_of_X_remainder2 (A 0.18-0.22, B 0.27-0.28), "
              "remainder_clean_X_after_pillars 0.43-0.48. Lattice and diameters: ledger §0c (triangular 4.49 mm, "
              "eff. 1.0-1.5 mm), detector_rnd/pillars (A 1.25, B 1.43). No M3 number from the pillar report is used "
              "(its 0.8-0.9 deg caption is a mislabel; Paper I gives 0.05 deg). Sub-pitch: subpitch_A_X (data s68 "
              "0.57-0.71, chi2 41/5; A Y and B X flat, chi2 4.9 and 2.1; toy imaging rms <= 0.016 deg2 against data "
              "0.058, Gaussian control up to 0.010). Imaging cost: imaging_cost_deg2 0.007-0.046 (offsets 390-200 um), "
              "0.08-0.22 deg. DEFAULT (WS2 question 4): the X-only imaging cost gets one sentence, with the reason it "
              "cannot carry the Y remainder. 8.5 deg = atan 0.15. Pillars are not cited to Paper I: Paper I v5 "
              "02_chambers.tex:154 still gives the wrong mask (0.6 mm, 4.68 mm), under the publication block. The "
              "cross-reference to sec:kernel assumes Section 2 hunk 2 (on X the footprint comes from the resistive "
              "strips) and matches Section 4 hunk 1."),
    dict(id='9', title='Depth bins: the 25 degree value is not significant; 20 ns bins on bench data',
         start=r'''Even with a
perfect model this degrades steep tracks and reads them shallow:''',
         end=r'''A finer charge grid costs about three times more columns and has not been tested on data.''',
         new=r'''Even with a
perfect model this degrades steep tracks and reads them shallow. In the simulation the bias is $-0.23$ and
$-0.51$\textdegree{} at 30 and 40\textdegree. At 25\textdegree{} it is $-0.08\pm0.06$\textdegree, which is not
significant. The resolution grows from 0.34\textdegree{} at 20\textdegree{} to 1.35\textdegree{} at 40\textdegree. With
20\,ns bins the bias stays within 0.1\textdegree{} up to 45\textdegree{} and the resolution within 0.27 to
0.41\textdegree. The cause is that when $v\,\Delta t\tan\theta$ approaches the strip pitch, a charge that is uniform
within a bin cannot represent clustered ionisation. The effect vanishes in the simulation without clustering. On the
bench it is small ($\sim-0.05$\textdegree{} at 20\textdegree), but it is the main term for tracks at 30 to
45\textdegree. A finer charge grid costs about three times more columns. On the bench data, where the tracks are
within 20\textdegree, 20\,ns bins improve the resolution by 1 to 3\,\% on three of the five chambers. They have not
been tested on steep tracks.''',
         note="Audit resolution_floor #14 (ws_floor/results/summary.json: n = 200 per angle, bias error ~0.06 deg at "
              "25 deg, so -0.08 is not significant; -0.23 and -0.51 are) and #15 (fc_sigma0_trade/REPORT.md:64, "
              "10-27: 20 ns bins give s68 -1 to -3 % on B, A, E and are neutral on C, D; never run on steep tracks). "
              "Same wording as Section 7 hunks 10-11. Colon and semicolon split."),
    dict(id='10', title='Figure caption: the two footings of the measured markers',
         old=r'''markers are the measured resolution against the reference (X filled, Y open; the widths include the
  reference's error).''',
         new=r'''markers are the measured resolution against the reference, with the map of the drift direction (coloured)
  and with the bow correction alone (grey). X is filled and Y open. The widths include the error of the reference,
  about 0.05\textdegree.''',
         note="WS1 step 5: figs/make_toy_floor.py now reads a pinned snapshot and draws both footings, the map in "
              "chamber A's colour and the bow only in grey (make_toy_floor.py:8,124-125); figures/toy_floor.pdf was "
              "rebuilt by WS1. Reference error: Paper I 04_angle.tex:53-56."),
    dict(id='11', title='Section state',
         start=r'''\sectionstate{partial}{\texttt{rerun/model\_audit/ws\_floor} (F3, 2026-10-27);''',
         end=r'''Replaces the withdrawn ``$\sim$1\textdegree{} physics floor''.}''',
         subs=[(r'''Replaces the withdrawn ``$\sim$1\textdegree{} physics floor''.}''',
                r'''Replaces the withdrawn ``$\sim$1\textdegree{} physics floor''. 2026-12-21 (WS2): budget on the map angles, pillar and sub-pitch simulations \texttt{rerun/paper1\_floor/update\_2026-12-21/} (\texttt{UPDATE\_2026-12-21.md}, \texttt{results.json}); figure on both footings (WS1). Not recomputed: the bootstrap share (dropped) and the $\chi^2$/dof ratio.}''')],
         note="Records the sources of the update and what was not recomputed."),
]
