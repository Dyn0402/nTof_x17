TARGET = 'tpc_mixing_review/sections/05_measurements.tex'
OUT = 'P3_S05_measurements'
OUT_DIR = 'paper2/review/crosspaper'
TITLE = 'Paper III, Section 5 (measurements): citations of Paper II for content Paper II does not contain (2026-12-21)'
INTRO = ("Paper III cites Paper II for several analyses that were in the hits part of Paper II before the split and "
         "that Paper II no longer contains: the residual-bootstrap windows, the single slope ratios of the four "
         "chambers, chamber E's over-prediction, the channel-map test and the kernels with a same-time term. These "
         "are Paper III's own analyses (papers/paper2/hits_daq/), so the suggestions drop the citation and let "
         "Paper III state them. Two sentences also carried the old resistive strips, 550 um centred on the pads. "
         "They now use the strips as built, 486 um on the 780 um pitch. The known-angle citation (0.98) is left for "
         "decision D2.")
HUNKS = [
    dict(id='1', title='Regenerated windows: Paper III\'s own method',
         old=r'''so that the hit emulators can be run on windows whose truth is
known exactly~\cite{paperII}.''',
         new=r'''so that the hit emulators can be run on windows whose truth is
known exactly.''',
         note="Paper II describes the forward model (its Section 4) but not the regeneration with the residual added "
              "back. That is the residual bootstrap (rerun/paper1_floor/boot_extract.py, BOOTSTRAP_2026-11-01.md), "
              "used by Paper III's own p0_xbias.py (papers/paper2/hits_daq/P0_XBIAS_2026-11-05.md, 'Method'). Paper "
              "II's Section 5 review file drops the bootstrap share, so nothing about it is left in Paper II. The "
              "sentence describes the method in full, so it needs no citation. Not one of the audit's eight items; "
              "added because it is the same method as hunk 2."),
    dict(id='2', title='Four chambers: the clean planes and their residuals',
         old=r'''(the residual-bootstrap extraction of~\cite{paperII}; 2\,129, 6\,119, 6\,388 and 375 planes for B,
A, E and D)''',
         new=r'''(each with its fit and its residual, as for chamber~A above; 2\,129, 6\,119, 6\,388 and 375 planes
for B, A, E and D)''',
         note="Audit crosspaper 1e: 'residual-bootstrap extraction (P3 05:127)' is absent from Paper II. The windows "
              "are the boot_extract.py extractions that P0_XBIAS uses (hits_daq/P0_XBIAS_2026-11-05.md, 'Method'). "
              "'As for chamber A above' points to the test-bed paragraph (hunk 1)."),
    dict(id='3', title='Single slope ratios: Paper III\'s own measurement',
         old=r'''Over the inclined planes as a whole the single
slope ratios of~\cite{paperII} order the four chambers with $D_{RC}$ on Y,''',
         new=r'''Over the inclined planes as a whole, the single ratio of the hit slope to the fit slope orders the four
chambers with $D_{RC}$ on Y,''',
         note="Audit crosspaper 1e: the ratios 1.27/1.37/1.42/1.53 (E, A, B, D) and the model's 1.48/1.43/1.49/1.54 "
              "are in P0_XBIAS_2026-11-05.md (table 'Result', column data and production model), Paper III's own "
              "analysis. Paper II does not contain them. The numbers are unchanged."),
    dict(id='4', title='Chamber E\'s over-prediction: no citation',
         old=r'''its model over-predicts its hit bias at
large angles~\cite{paperII},''',
         new=r'''its model over-predicts its hit bias at
large angles,''',
         note="Audit crosspaper 1e. Source: P0_XBIAS_2026-11-05.md, 'Reading' (det4 = chamber E: the model "
              "over-predicts by 10 % X / 21 % Y, mostly at the largest angles). The same table gives it (E Y data "
              "1.27 against model 1.48), so Paper III shows it itself."),
    dict(id='5', title='Table: chamber D\'s Y slope ratio, no citation',
         old=r'''slope ratio 1.53 (data) / 1.54 (model) over the inclined planes~\cite{paperII}}''',
         new=r'''slope ratio 1.53 (data) / 1.54 (model) over the inclined planes}''',
         note="Same source as hunk 3 (P0_XBIAS_2026-11-05.md, det7 = chamber D, Y)."),
    dict(id='6', title='Resistive strips as built: 486 um on the 780 um pitch',
         old=r'''as it should be
if the footprint across the strips includes the equalisation of the avalanche charge over the \SI{550}{\micro\metre} strip
width~\cite{paperII}.''',
         new=r'''as it should be
if the footprint across the strips includes the image of each resistive strip on the readout. The resistive strips are
\SI{486}{\micro\metre} wide on the \SI{780}{\micro\metre} pad pitch, with their gaps over the pad centres, so each
resistive strip lies over the border of two pad columns~\cite{paperI}. The charge that lands on a resistive strip is
therefore seen by both columns at once.''',
         note="Audit crosspaper 1e: '550 um strip width' is wrong. Ledger (docs/detector_spec/"
              "DECISIONS_LEDGER_2026-12-17.md) locks 486 on 780 um, gaps over the pad centres (2026-12-16); Paper I "
              "v5 02_chambers.tex:65,76 says the same, so Paper I is the citation. The mechanism is the one WS5 gives "
              "for the X footprint (papers/paper2/update_2026-12-21/ws5_model/README.md, 'The physical origin': "
              "image of the strips on the two pad columns, 0.26-0.34 mm), which keeps the sentence's argument (a "
              "footprint across the strips that the view along them does not have). The imaging calculation has no "
              "paper home yet (WS5 open item), so Paper II is not cited for it."),
    dict(id='7', title='Channel-map test: Paper III\'s own',
         old=r'''A channel-map test~\cite{paperII} assigns most of the''',
         new=r'''A channel-map test assigns most of the''',
         note="Audit crosspaper 1e. The test is in Paper III's coupling study (papers/paper2/hits_daq/coupling/, "
              "report_coupling; REVIEW_COUPLING_2026-11-09.md Q4: X 1.34 +- 0.04 % inside a chip against 0.45 +- 0.11 % "
              "across). The rest of the sentence already says what it compares. Paper II does not contain it."),
    dict(id='8', title='Kernels with a same-time term: Paper III\'s own fit',
         old=r'''the shape of the kernels fitted with a footprint and a same-time term ($\sigma_0 = \SI{0.25}{mm}$ with
$k_1 = 0.06$ on X; \SI{0.12}{mm} with $0.09$ on Y~\cite{paperII}).''',
         new=r'''the shape of the kernels that we fit with a footprint and a same-time term ($\sigma_0 = \SI{0.25}{mm}$ with
$k_1 = 0.06$ on X, and \SI{0.12}{mm} with $0.09$ on Y).''',
         note="Audit crosspaper 1e. The fit is Paper III's (NUMBERS.md, phase table: 'free (sigma0 0.25 + k1 0.06)'; "
              "hits_daq/coupling/fit_kernel.py). Paper II's production kernel has no same-time term (its Section 4)."),
    dict(id='9', title='Imaging of the resistive strips on the far neighbour, as built',
         old=r'''a factor two to five below the 15 to 30\,\% of the strip-$\mu$TPC literature, and
consistent with the published fraction that a floating resistive strip images onto the adjacent readout column for this stack-up
($\sim 1\,\%$ per side~\cite{paperII}) only if a further same-time process is present.''',
         new=r'''a factor two to five below the 15 to 30\,\% of the strip-$\mu$TPC literature. We computed the image of the
resistive strips on the pad columns for the board as built. It gives at most 0.8\,\% on the far neighbour, where the
data's floor is 6 to 7\,\% on X. The floor therefore needs a further same-time process.''',
         note="Audit crosspaper 1e. The '~1 % per side' was the imaging fraction for strips 550 um wide centred on the "
              "pads, which is not the board. With the strips as built (486 on 780 um, over the column borders) the "
              "imaging gives at most 0.8 % on the far side, against 7.6 % in the data at the strip edge "
              "(papers/paper2/update_2026-12-21/ws5_model/README.md, 'The far-side floor'; "
              "papers/paper2/hits_daq/results/coupling_imaging_kernel.json). The conclusion of the sentence "
              "(a further same-time process is needed) is unchanged, and the next sentence ('Its physical origin is "
              "not identified') still follows. 6 to 7 % is Paper III's own X floor, 0.060-0.067, a few lines above. "
              "The calculation has no paper home yet (WS5), so it is stated here without a citation."),
]
