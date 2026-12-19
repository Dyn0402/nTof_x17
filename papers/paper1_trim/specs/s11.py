TARGET = 'paper1_v5/sections/11_conclusions.tex'
OUT = 'S11_conclusions'
TITLE = 'Paper I, Section 11: proposed shorter text'
TR_HEAD = 'From Section 11 of Paper I (summary and conclusions)'
INTRO = ("The conclusions are the one place where repeating a result is right, so the suggestions are few. They "
         "remove qualifications that belong to the sections. The paragraph that compares with the literature is still "
         "to be written (the note at the end of the section): it needs numbers from the ATLAS, T2K and "
         "charge-dispersion papers that I have not checked, so I did not draft it.")
HUNKS = [
    dict(id='1', title='Table 3, caption',
         start=r'The angular resolutions are those of the maps of the drift direction',
         end=r'the end of the depth grid are left out.',
         new=r'''The conditions of the angular resolutions are given in \TR{T-app:chamberangles}.''',
         migrate=True,
         note="The conditions of the angular resolutions are in the TR section that Section 4 already cites."),
    dict(id='2', title='What a chamber delivers',
         start=r'This resolution depends little on the track angle, the gain and the drift field',
         end=r'the uncertainty on their opening angle is 1.0\textdegree.',
         subs=[(r', and it is measured on tracks that were held out of the fit of the map of the drift direction', ''),
               (r', and the measured velocity also serves as a monitor of the water content of the gas', ''),
               (r', and the uncertainty on their opening angle is 1.0\textdegree', '')],
         note="Three clauses go: the held-out tracks (Section 4), the velocity as a monitor of the water "
              "(Section 5.3) and the uncertainty on the opening angle (Section 7.4)."),
    dict(id='3', title='What varies between chambers',
         start=r'At the voltage of the long runs, these discharges cost 17 and',
         end=r'90\,\% (\cref{sec:hvscan}).',
         new=r'''In short voltage scans, both chambers were more efficient at lower voltage, at around 85 to
90\,\% (\cref{sec:hvscan}).''',
         note="The 17 and 24 % of tracks lost at the voltage of the long runs are in Section 6.2."),
    dict(id='4', title='The orientation of the strips',
         start=r'Chamber~A measures the angle better along the strips (0.76\textdegree{} across,',
         end=r'chamber~B measures it better across them',
         new=r'''Chamber~A measures the angle better along the strips, chamber~B measures it better across them''',
         note="The two numbers in parentheses are in the first paragraph of the conclusions and in Table 3."),
]
