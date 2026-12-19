TARGET = 'paper1_v5/main.tex'
OUT = 'S00_abstract'
TITLE = 'Paper I, abstract: proposed shorter text'
HTML = False
INTRO = ("One suggestion, for the second half of the abstract (about 220 words now, about 170 proposed). The first "
         "three sentences do not change. It also corrects one inconsistency: the abstract says that the resolution is "
         "independent of the track angle within ±20°, and Section 4 shows this between −16° and +16°.")
HUNKS = [
    dict(id='1', title='Abstract, from the fourth sentence',
         start=r'With a reconstruction that fits the full',
         end=r'separate two good chambers from three.',
         new=r'''With a reconstruction that fits the full
strip-by-time waveform image, the best chamber measures it to 0.8\textdegree{} in one view and 0.7\textdegree{} in
the other, and this resolution depends little on the track angle within $\pm16$\textdegree. The drift velocity and the
drift gap are calibrated from the data themselves, in two independent ways that agree to 2\,\%. The best chamber
detects 94.8\,\% of single tracks over its full active area. The two views carry equal charge, which pairs the
segments of two particles in one chamber correctly in 97.7\,\% of events. We also report an intrinsic position
resolution of about 120\,\textmu m, an event time resolution of 40\,ns, the bow of every readout board and its
correction, and the production defects that separate two good chambers from three.''',
         note="Removed: the independence of the gain and of the drift field, the 0.14° of the reference telescope, "
              "the chamber as a monitor of water and oxygen, the split of the inefficiency into hardware and δ-rays, "
              "the 1.3 to 1.9 mm of the bow, and the field fringe. All are in the conclusions. \"A single chamber\" "
              "becomes \"the best chamber\", because the numbers are those of chamber A."),
]
