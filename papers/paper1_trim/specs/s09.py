TARGET = 'paper1_v5/sections/09_as_built.tex'
OUT = 'S09_as_built'
TITLE = 'Paper I, Section 9: proposed shorter text'
TR_HEAD = 'From Section 9 of Paper I (the chamber as built)'
INTRO = ("The bow and the fringe field stay, each with its figure and its physical explanation. The suggestions "
         "remove the formula of the second observable, which is in Appendix B, the resolutions of chamber A before "
         "and after each correction, which Section 4 gives, and the sizes of the three edge effects, which the TR "
         "gives with their figure.")
HUNKS = [
    dict(id='1', title='Section 9.1, the drift direction',
         start=r'\emph{Drift direction.} If the drift lines leave the mesh',
         end=r'with $r_f$ between 0.52 and 1.00 (\crefp{fig:bowdepths}{b}).',
         new=r'''\emph{Drift direction.} If the drift lines leave the mesh perpendicular to its surface, the fitted transverse rate
acquires an offset $w_0$ that is proportional to the local slope of the mesh. For a dish, $w_0$ must therefore vary
linearly across the chamber, with a
slope fixed by the curvature measured from the positions. We observe this linear variation in all ten chamber views
(\crefp{fig:bowdepths}{b}).''',
         migrate=True,
         note="The formula and the factor r_f go. Appendix B derives the formula and shows r_f for the ten views."),
    dict(id='2', title='Section 9.1, what the correction gains',
         start=r'It improves the angular resolution by a median of 16\,\% over',
         end=r'The position residual improves by 5 to 18\,\%.',
         new=r'''It improves the angular resolution by a median of 16\,\% over
the ten views, and the position residual by 5 to 18\,\%.''',
         migrate=True,
         note="The resolutions of chamber A before and after the quadratic correction (1.10 to 0.99° and 1.07 to "
              "0.90°) go to the TR."),
    dict(id='3', title='Section 9.1, the map',
         start=r'The map improves chamber~A further, from 0.99 to 0.76\textdegree{} in X',
         end=r'0.69\textdegree{} in Y.',
         new='',
         migrate=True,
         note="Section 4 gives the resolution with the map and the improvement of 23 %."),
    dict(id='4', title='Section 9.2, the three effects at the sides',
         start=r'We observe three effects, all of which extend over the same distance',
         end=r'the field cage are described in \TR{T-app:edgedetail}.',
         new=r'''We observe three effects, all of which extend over the same distance
from the side \TR{T-app:edgedetail}. The X angle is biased, the drift column is longer, and the efficiency reaches its
plateau only 10 to 20\,mm from an $x$ side, compared to about 5\,mm from a passivated $y$ side. A fringe field that
extends this far is what we expect for a gap of 28\,mm: the field of an open edge decays with a length of about
$g/\pi\approx9$\,mm, so three such lengths reach 30\,mm. The field cage does not shorten this region.''',
         migrate=True,
         note="The sizes of the bias of the angle and of the longer drift column go. The TR gives them with their "
              "figure."),
]
