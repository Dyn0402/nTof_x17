TARGET = 'paper1_v5/sections/08_position_time.tex'
OUT = 'S08_position_time'
TITLE = 'Paper I, Section 8: proposed shorter text'
TR_HEAD = 'From Section 8 of Paper I (position and time resolution)'
INTRO = ("The position and the time matter less for the search than the angle, so this section can be short. The TR "
         "describes both measurements in full (its Sections on the position resolution and on timing), and Table 3 "
         "gives the numbers of the other chambers.")
HUNKS = [
    dict(id='1', title='Opening paragraph',
         start=r'This section reports the position resolution and the time resolution of a chamber',
         end=r'the gain.',
         new='',
         note="The sentence that lists the content of the section goes."),
    dict(id='2', title='Section 8.1, the subtraction',
         start=r'We remove the scattering by',
         end=r'128--148\,\textmu m in Y.',
         new=r'''After both are removed, the contribution of the chamber is $128\pm33$\,\textmu m in X and $113\pm36$\,\textmu m in Y
\TR{T-app:positiondetail}.
The subtraction dominates the uncertainty. A second measurement of the pointing resolution gives between 128 and
170\,\textmu m.''',
         migrate=True,
         note="The method of the subtraction (the extrapolation to χ² → 0, the pointing resolution from two "
              "chambers) is in the TR. The result, its uncertainty and the second estimate stay."),
    dict(id='3', title='Section 8.1, the beam',
         start=r'The two setups agree. The measurement is described in full',
         end=r'\TR{T-app:positiondetail}.',
         new=r'''The two setups agree.''',
         note="The pointer to the TR moved into suggestion 2, so this sentence goes. If you reject suggestion 2, "
              "reject this one too."),
    dict(id='4', title='Section 8.2, the two parts of the time resolution',
         start=r'The resolution can be separated into two parts.',
         end=r'chamber~C of 78\,ns \TR{T-app:gain}.',
         new=r'''The part of this resolution that is uncorrelated between the two views, measured from the width of
$(t_X-t_Y)/\sqrt2$, is 22\,ns. In a TPC a time corresponds to a depth: at a
drift velocity of 36\,\textmu m/ns, the event time resolution corresponds to 1.5\,mm along the drift direction.
The event time resolutions of the other chambers are between 42 and 78\,ns (\cref{tab:summary}; \TR{T-app:gain}).''',
         migrate=True,
         note="The part common to the two views (38 and 37 ns) goes to the TR. The values of chambers B, C and D are "
              "in Table 3."),
    dict(id='5', title='Section 8.2, time walk and drift field',
         start=r'A correction for time walk changes the time resolution',
         end=r'Its dependence on the drift field is shown in \TR{T-app:gain}.',
         new='',
         migrate=True,
         note="The two sentences go to the TR, which has the time-walk correction and the drift-field scan."),
]
