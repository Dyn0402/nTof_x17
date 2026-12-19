TARGET = 'paper1_v5/sections/07_two_particles.tex'
OUT = 'S07_two_particles'
TITLE = 'Paper I, Section 7: proposed shorter text'
TR_HEAD = 'From Section 7 of Paper I (two particles in one chamber)'
INTRO = ("The opening paragraph, the pairing subsection with its result and the separation curve stay as they are. "
         "The suggestions shorten the charge balance, turn the list of three configurations into prose, and reduce "
         "the caveats of the overlay to the two that matter for a pair. Suggestion 1 removes an inconsistency: the "
         "core width of chamber D was given as 0.014 two sentences after a range of 0.017 to 0.028 for the other "
         "chambers.")
HUNKS = [
    dict(id='1', title='Section 7.1, the charge balance',
         start=r'Its median is 0.485 in chamber~A and 0.513 in chamber~B',
         end=r'has a width of 0.014, the same as in chamber~A.',
         new=r'''Its median
is 0.485 in chamber~A, and between 0.485 and 0.513 in the other chambers (\cref{tab:summary}). Track by track, $f$
scatters around its median with a core width of 0.014 in chamber~A, and of 0.017 to 0.028 in the other chambers. The balance does not depend on the position or the angle of the track.''',
         migrate=True,
         note="The definition of the core width and the tail of chamber D go to the TR."),
    dict(id='2', title='Section 7.2, the three configurations',
         start=r'They occur in three configurations (event displays in \TR{T-app:twodisplays}):',
         end=r'of the muon from 41 to 54\,\%.',
         new=r'''They occur in three configurations (event displays in \TR{T-app:twodisplays}). In 71\,\% of these events the two
particles are separate in both views, and the muon is detected in $95.6\pm0.8$\,\% of them, as often as when it is
alone. In 19\,\% the two particles are separate in one view and merged in the projection of the other, and the muon
is detected in $47\pm4$\,\% of them. In the remaining 10\,\%, the muon is clean in both views and a separate, large
deposit lies elsewhere in the plane. The event then exceeds the 50 strips above which the reconstruction treats an
event as a discharge, and nothing is fitted. Over all three configurations, the muon is detected in $77.0\pm1.4$\,\%
of the events. The reconstruction addresses the second configuration with a joint fit. This fit offers a second track
to a merged column when the charge of the other view supports it, and it raises the detection of the muon in merged
events from 41 to 54\,\%.''',
         migrate=True,
         note="The list becomes prose, with fractions in place of the numbers of events (662, 176 and 93 of 931). "
              "The numbers of events, the 1 % of the third configuration and the 195 events of the test of the joint "
              "fit go to the TR."),
    dict(id='3', title='Section 7.4, opening angle and separation',
         start=r'This is close to $\sqrt2$ times the resolution of a single track.',
         end=r'0.7 to 1.1\,mm \TR{T-app:twotrackdetail}.',
         new=r'''This is close to $\sqrt2$ times the resolution of a single track \TR{T-app:twotrackdetail}.''',
         migrate=True,
         note="The resolution on the separation of the two tracks goes to the TR. The paper needs the opening angle."),
    dict(id='4', title='Section 7.4, the caveats',
         start=r'Three caveats apply.',
         end=r'but not for an accidental coincidence.',
         new=r'''Two limits of this measurement matter for a pair. First, both particles are minimum-ionizing muons within
$\pm20$\textdegree{} of the normal. Second, the two tracks start at the same time, which is correct for a pair from
one decay but not for an accidental coincidence.''',
         migrate=True,
         note="The two technical caveats of the overlay go to the TR: the noise is added twice, and the summed "
              "signal saturates at the limit of the ADC."),
]
