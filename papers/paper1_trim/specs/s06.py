TARGET = 'paper1_v5/sections/06_efficiency.tex'
OUT = 'S06_efficiency'
TITLE = 'Paper I, Section 6: proposed shorter text'
TR_HEAD = 'From Section 6 of Paper I (operating point and efficiency)'
INTRO = ("Section 6 keeps its five subsections, because other sections and Appendix A refer to them. The suggestions "
         "remove what Appendix A or Table 3 already give: the choice of the matching radius, the scan numbers of "
         "chambers C and D, the efficiencies of the five chambers, the efficiency per view, and the recovery test of "
         "the δ-rays. One thing to check, which I did not change: in Section 6.4 the loss classes named in the text "
         "add up to 4.6 %, and the total loss is 5.2 %.")
HUNKS = [
    dict(id='1', title='Section 6.1, the matching radius',
         start=r'We choose the radius at the knee of the',
         end=r'an unrelated track matches is 0.07\,\%.',
         new='',
         note="Appendix A gives the choice of the radius and the probability of a chance match. The systematic "
              "uncertainty from the radius stays."),
    dict(id='2', title='Section 6.2, chambers C and D',
         start=r'Both are more efficient below the voltage of their',
         end=r'24\,\% of their tracks to discharges.',
         new=r'''Both are more efficient below the voltage of their
long runs: the efficiency of chamber~C rises to $85.8\pm1.9$\,\% at 480\,V, and that of chamber~D to $89.8\pm2.5$\,\%
at 430\,V (\cref{tab:summary}). These scan numbers are indications only, since each scan point holds only 120 to 720
reference rays. At the 495\,V of their long runs, chambers C and D lose 17 and
24\,\% of their tracks to discharges.''',
         migrate=True,
         note="Removed: the 1.5 to 2.4 % of tracks lost at the best scan points, and the sentence that the long runs "
              "were taken before the scans were analyzed, which Section 3.4 says. Chamber D is given as in Table 3."),
    dict(id='3', title='Section 6.3, five chambers',
         start=r'The five chambers and their defects were introduced with the efficiency maps',
         end=r'1.7\,\% of the tracks of chambers A and B.',
         new=r'''In the interior and at the voltage of the long runs,
the kept-track efficiency is 92.3\,\% for chamber~A and 90.3\,\% for chamber~B. No single loss class accounts for more
than 1.7\,\% of the tracks of these two chambers. Chambers C, D and E are less efficient, between 41 and 74\,\%,
because of the defects described in \cref{sec:datasets} (\cref{tab:summary}).''',
         migrate=True,
         note="The efficiencies of chambers C, D and E are in Table 3. The 71.3 % of chamber E in its live bands goes "
              "to the TR."),
    dict(id='4', title='Section 6.4, setting aside second particles',
         start=r'To answer this, events with a second particle in the',
         end=r'We use the two views of the chamber instead.',
         new=r'''To answer this, events with a second particle in the
chamber must be set aside, without letting the chamber's own failures decide which events are
removed. We use the two views of
the chamber for this.''',
         migrate=r'''The reference telescope cannot identify the events with a second particle in the chamber, because the second particles are mostly local, soft secondaries.''',
         note="The sentence on why the telescope cannot identify these events goes to the TR."),
    dict(id='5', title='Section 6.4, uniformity over the track angle',
         start=r'We measure the single-track efficiency in the interior in 5\textdegree{} bins',
         end=r'trend with the magnitude of the angle.',
         new=r'''We measure the single-track efficiency in the interior in 5\textdegree{} bins of the
reference angle. As a function of the polar angle up to 25\textdegree, it stays between 94.7 and 96.0\,\%
(\cref{app:effdef}). We see no
trend with the magnitude of the angle.''',
         note="The ranges per view are in Appendix A. The text keeps the polar angle, which is the quantity of the "
              "requirement."),
    dict(id='6', title='Section 6.5, the opening',
         start=r'The reconstruction of \cref{sec:reco} fits a straight line, with a free charge profile',
         end=r'comes from muons accompanied by a knock-on electron, or $\delta$-ray.',
         new=r'''The reconstruction of \cref{sec:reco} fits a straight line, with a free charge profile along that line. Any charge in
the chamber that does not lie on a straight line is therefore either fitted as if it did, or left unexplained. The largest loss of single tracks, 2.4\,\%
(\cref{sec:single}), comes from muons accompanied by a knock-on electron, or $\delta$-ray.''',
         note="The two sentences on how straight a GeV muon is go. Two paragraphs become one."),
    dict(id='7', title='Section 6.5, the recovery test',
         start=r'We find that these events cannot be recovered by a small addition to the forward model.',
         end=r'short, curling track that extends over 5 to 10 strips.',
         new=r'''We find that these events cannot be recovered by a small addition to the forward model, such as a compact deposit next
to the track (\cref{app:effdef}). The reason is that the deposit is itself a short, curling track that extends over 5 to 10 strips.''',
         migrate=True,
         note="The numbers of the test (350 views, 71.4 to 72.9 %) go to the TR. Appendix A reports the attempt to "
              "recover each loss class."),
]
