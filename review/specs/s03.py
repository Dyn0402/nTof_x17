TARGET = 'paper2/sections/03_hits_fail.tex'
OUT = 'P2_S03_hits_fail'
OUT_DIR = 'paper2/review'
TITLE = 'Paper II, Section 3 (Why hit times fail): update of 2026-12-21'
INTRO = ("The event display stays as it is. Its waveform-fit angles (8.7/8.1 degrees) are converted without the bow "
         "correction and without the map of the drift direction, which the paper now applies as the last step of the "
         "calibration (D1). Following WS1's recommendation, the text and the caption say so instead of remaking the "
         "figure: on the map footing the selection rule picks another event. The other suggestions name the cuts "
         "behind the 2,082 tracks and split three sentences joined by colons.")
HUNKS = [
    dict(id='1', title='Several strips carry charge at once',
         old=r'''Each strip's pulse is
several samples long and, more important, several strips carry charge at any one time: the charge of one depth is
shared among neighbouring strips by the spreads of \cref{sec:kernel}, so one strip receives charge from a range of
depths.''',
         new=r'''Each strip's pulse is
several samples long. More important, several strips carry charge at any one time. The spreads of \cref{sec:kernel}
share the charge of one depth among neighbouring strips, so one strip receives charge from a range of depths.''',
         note="Style only: the colon join becomes three sentences (audit 1h)."),
    dict(id='2', title='The angles of the event; the fit angle is without the map',
         start=r'The ladder of hit times is therefore shorter in time than the drift across',
         end=r'gives 8.7\textdegree{} and 8.1\textdegree.',
         new=r'''The ladder of hit times is therefore shorter in time than the drift across
the column, and a line through it gives a steeper track. In this event the hit line is at 10.4\textdegree{} in both
views, while the reference track is at 9.0\textdegree{} (X) and 8.3\textdegree{} (Y). The waveform fit of
\cref{sec:model} gives 8.7\textdegree{} and 8.1\textdegree. These two fit angles are converted without the bow
correction and without the map of the drift direction (\cref{sec:calibration}).''',
         note="Audit section 4 (section 3 event display); tiers_sps/findings.md 14, lineage_figs/findings.md 15; WS1 "
              "step 4 (update_2026-12-21/ws1_angles/README.md, results.json event6693_x/_y). Event 6693: fit no map "
              "8.73/8.09 (the figure), bow only 8.87/8.38, map cross-validated 8.36/7.92 degrees (production map "
              "8.40/7.96). WS1 recommends the label (open question 2 for Dylan); the alternative is to remake the "
              "figure on the map footing, where the rule picks Run 2 event 49971 and 6693 is rank 189. The name 'map "
              "of the drift direction' is Paper I's; it must match whatever section 4 calls the map step (D1). The "
              "colon join becomes separate sentences."),
    dict(id='3', title='How the event was chosen',
         start=r'The event was not chosen for effect:',
         end=r'and the residual of the waveform fit.',
         new=r'''The event was not chosen for effect. We take the 2\,082 tracks of the two runs between 8\textdegree{} and
16\textdegree{} that have at least five hit strips and no saturated strip in both views. Of these, it is the one
closest to the median in both the hit-line bias (ratio of the slopes 1.16 in X and 1.27 in Y) and the residual of
the waveform fit, with the fit angle converted as above.''',
         note="tiers_sps/findings.md 14: the 2,082 also include the >= 5 hit strips and no-censored-strip cuts "
              "(rule in figs/make_event_waveforms.py:13-16, figs/out/event_waveforms.json n_candidates 2082; "
              "0.14 <= |tan_ref| < 0.28 is 8.0-15.6 degrees). 'Converted as above' is needed because the rule picks "
              "this event only on the no-map footing (WS1 step 4). 1.16/1.27 are the medians of the set "
              "(med_r 1.159/1.271), unchanged."),
    dict(id='4', title='Why the effect grows near the drift direction',
         old=r'''The effect grows as the track approaches the drift direction, because the column then covers fewer strips and its
ends weigh more, and it is the same for a rising-edge, constant-fraction, peak or matched-filter time, because it is
in the charge that reaches the strip and not in how the time is read off.''',
         new=r'''The effect grows as the track approaches the drift direction, because the column then covers fewer strips and its
ends weigh more. The effect is the same for a rising-edge, constant-fraction, peak or matched-filter time, because it
is in the charge that reaches the strip and not in how the time is read off.''',
         note="Style only: one sentence with two claims becomes two."),
    dict(id='5', title='Figure caption: the fit angles are without the map',
         old=r'''The reference angle is 9.0\textdegree{} (X) and 8.3\textdegree{} (Y), the waveform fit gives
  8.7\textdegree{} and 8.1\textdegree, and the hit line 10.4\textdegree{} in both views. The event is the most typical of
  2\,082 in both the hit bias and the fit residual; the measurement of the bias is in~\cite{paperIIb}.''',
         new=r'''The reference angle is 9.0\textdegree{} (X) and 8.3\textdegree{} (Y). The waveform fit gives
  8.7\textdegree{} and 8.1\textdegree, converted without the bow correction and without the map of the drift
  direction. The hit line gives 10.4\textdegree{} in both views. The event is the most typical of 2\,082 in both the
  hit bias and the fit residual. The measurement of the bias is in~\cite{paperIIb}.''',
         note="Same label as hunk 2, in the caption (WS1 step 4: 'say without the angle map in the text and in the "
              "caption'). The semicolon and the joined list become sentences."),
]
