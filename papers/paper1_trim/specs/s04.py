TARGET = 'paper1_v5/sections/04_angle.tex'
OUT = 'S04_angle'
TITLE = 'Paper I, Section 4: proposed shorter text'
TR_HEAD = 'From Section 4 of Paper I (angular resolution)'
INTRO = ("Section 4 carries the main result, so the argument stays. The suggestions remove the opening paragraph, "
         "numbers that are given a second time in Section 9.1 or in Table 3, and details of the method. Suggestion 2 "
         "also removes one of the inconsistencies (the tail fraction was given at two thresholds). The definition of "
         "the angle scale and the paragraph on the beam do not change, because the appendices use the term.")
HUNKS = [
    dict(id='1', title='Opening paragraph',
         start=r'The angle of a track follows from the fitted transverse rate',
         end=r'This section gives the angular resolution that results.',
         new='',
         note="The three sentences repeat Section 3.3 and announce Section 5. The section then starts with "
              "\"We measure the angular resolution with cosmic muons\"."),
    dict(id='2', title='Figure 9, caption',
         start=r'\caption{Angular resolution of chamber~A on cosmic muons',
         end=r'with no clipping.}',
         subs=[(r', with the angle of the map of the drift direction, cross-validated in five blocks of time', ''),
               (r'The residual is beyond $\pm6$\textdegree{} for 3.2\,\% (X) and 3.3\,\% (Y) of the tracks.', ''),
               (r'$s_{68}$ is the 68th percentile of $|\theta_\mathrm{fit}-\theta_\mathrm{ref}-\mathrm{median}|$, with no clipping.', '')],
         migrate=r'In the figure of the angular resolution of Paper~I, the residual is beyond $\pm6$\textdegree{} for 3.2\,\% (X) and 3.3\,\% (Y) of the tracks. The angles of that figure are those of the map of the drift direction, cross-validated in five blocks of time.',
         note="Three things go. The map and its cross-validation, which the text explains. The definition of s68, which "
              "the text gives. The fraction of tracks beyond ±6° (3.2 and 3.3 %): the text gives 3.4 % beyond 5°, and "
              "two thresholds for the same tail read as an inconsistency."),
    dict(id='3', title='The map of the drift direction',
         start=r'The map improves the resolution of chamber~A by 23\,\% in both views.',
         end=r'0.90\textdegree.',
         subs=[(r'With the quadratic correction of the bow alone (\cref{sec:bow}), the resolution on the same tracks is 0.99\textdegree{} and 0.90\textdegree.', '')],
         migrate=True,
         note="The resolution with the quadratic correction alone goes. The comparison paragraph at the end of the "
              "section gives the same information (1.0° without the map)."),
    dict(id='4', title='The properties of the result',
         start=r'Three properties of this result are important.',
         end=r'where each bin holds only 50 to 340 tracks.',
         new=r'''Two properties of this result are important. First, the resolution is that of the chamber. The reference telescope
and the multiple scattering of the muons between its planes contribute at most 0.11\textdegree{} in X and
0.14\textdegree{} in Y to the residual, which changes the result by at most 2\,\%. Second, the resolution depends
little on the track angle. Between $-16$ and $+16$\textdegree{} the
resolution stays between 0.65 and 0.85\textdegree{} (\crefp{fig:angle}{c}). It rises to 0.9--1.1\textdegree{} in the
outer 4\textdegree{} of the range of the bench, where each bin holds only 50 to 340 tracks.''',
         migrate=True,
         note="The second of the three properties goes to the TR: the resolutions of Run 1 and Run 2 separately. "
              "Section 3.4 already says that the two runs agree on every quantity. The estimate of 0.05° for the "
              "reference goes too, and the measured bound stays."),
    dict(id='5', title='The other chambers',
         start=r'Chamber~B, the second good chamber, has a resolution of',
         end=r'they are given in \TR{T-app:chamberangles}.',
         new=r'''Chamber~B, the second good chamber, has a resolution of $0.80^\circ$ and $0.90^\circ$. The resolutions of chambers C,
D and E, which have the defects described in \cref{sec:datasets}, are between 1.0 and 2.3\textdegree{}
(\cref{tab:summary}). The conditions of these measurements differ between the chambers, and they are given in
\TR{T-app:chamberangles}.''',
         note="The six numbers of chambers C, D and E are in Table 3. The text gives their range."),
    dict(id='6', title='What it is compared with',
         start=r'A simulation of ideal events, passed through the same',
         end=r'We have not identified the origin of the rest~\cite{paperII}.',
         new=r'''A simulation of ideal events, passed through the same
reconstruction, gives 0.3--0.5\textdegree. We have not identified the origin of the whole
difference~\cite{paperII}.''',
         migrate=True,
         note="Two sentences become one. The factor of 1.5 to 2 and the part that comes from saturated strips go to "
              "the TR, and they belong to the companion paper."),
]
