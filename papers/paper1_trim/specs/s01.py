TARGET = 'paper1_v5/sections/01_introduction.tex'
OUT = 'S01_introduction'
TITLE = 'Paper I, Section 1: proposed shorter text'
INTRO = ("Section 1 was shortened twice already (v4, v5) and you edited it yourself, so little is left to remove without "
         "removing an argument. Two suggestions only. The opening paragraphs, Equations (1) and (2), the point-source "
         "comparison and the two figures stay as they are. \"TR\" is the technical report.")
HUNKS = [
    dict(id='1', title='Section 1.1, the two requirements',
         start='This makes the track itself, more than any one of its parameters',
         end='material as possible in front of the drift volume.',
         subs=[(' (those of the present chambers are in \\cref{sec:material})', ''),
               (' Both requirements call for as little\nmaterial as possible in front of the drift volume.', '')],
         note="Two things go. The cross-reference to Section 2.3 in the middle of the sentence on the air. The last "
              "sentence, which repeats the third paragraph of the Introduction (\"the tracker must put as little "
              "material as possible in front of its own measurement\")."),
    dict(id='2', title='Section 1.2, the list of results',
         start='This paper covers the chambers themselves',
         end='\\end{itemize}',
         new="""This paper covers the chambers themselves, characterized on the Saclay cosmic bench and in the CERN SPS H4 beam. The n\\_TOF
campaign and its physics will be reported separately. Measured with cosmic muons, the best of the five chambers has
an angular resolution of 0.76\\textdegree{} in the X view and 0.69\\textdegree{} in the Y view, and it detects
94.8\\,\\% of single tracks over its full active area. These are the two requirements of \\cref{sec:requirement}. When
two particles cross the chamber, the two views are paired correctly in 97.7\\,\\% of two-particle events.""",
         note="The results are said early, in three sentences instead of five list items (your answer 2). Each number "
              "that leaves is in its own section and in Section 11: the range of ±16°, the efficiency of 94.7 to "
              "96.0 % against the polar angle, the two-track separation above 18 mm, the position and time "
              "resolutions, and the 0.11 % of a radiation length. The outline paragraph after it does not change."),
]
