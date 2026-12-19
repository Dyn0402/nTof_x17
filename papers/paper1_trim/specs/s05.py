TARGET = 'paper1_v5/sections/05_gas.tex'
OUT = 'S05_gas'
TITLE = 'Paper I, Section 5: proposed shorter text'
TR_HEAD = 'From Section 5 of Paper I (drift velocity, drift gap and gas)'
INTRO = ("Section 5 has the most to give after Section 2. The two velocity measurements, the gap, the water fit and "
         "the drying stay as they are. The suggestions shorten the opening, the paragraph on the gaps of the other "
         "chambers, the oxygen paragraph and two captions. Suggestion 3 removes an inconsistency: the map of the "
         "drift direction improved the resolution by 25 % here and by 23 % in Section 4.")
HUNKS = [
    dict(id='1', title='Opening paragraph',
         start=r'A TPC measures the depth at which charge was deposited',
         end=r'therefore depends on $\vd$.',
         new=r'''The angle of a track is reconstructed as $\tan\theta=w/\vd$, where $w$ is the transverse drift rate
(\cref{sec:reco}). The angular resolution of \cref{sec:angle} therefore depends on the drift velocity $\vd$.''',
         note="The definition of the transverse drift rate is in Section 3.3 and is not repeated. The sentence on "
              "depth and time goes: the paper does not use the depth."),
    dict(id='2', title='Figure 10, caption',
         start=r'The tilt and the scale of the map of the drift direction \TR{T-app:gapmap} are',
         end=r'so this point is a lower limit (open circle, arrow).',
         subs=[(r'The tilt and the scale of the map of the drift direction \TR{T-app:gapmap} are applied to the reference slope, and only tracks inside the region of the map are used.', ''),
               (r' (in (a), the signal is still high where the data end)', '')],
         migrate=r'In panel (b) of the figure of the two drift velocities of Paper~I, the tilt and the scale of the map of the drift direction \TR{T-app:gapmap} are applied to the reference slope, and only tracks inside the region of the map are used. In panel (a), at 177\,V/cm, the signal is still high where the data end.',
         note="The sentence on how the map enters panel (b) goes to the TR, with the remark in parentheses on "
              "panel (a)."),
    dict(id='3', title='Section 5.1, the gaps of the other chambers',
         start=r'The same product gives the gap of the other four chambers:',
         end=r'improves the angle resolution of chamber~A by 25\,\% \TR{T-app:gapmap}.',
         new=r'''The same product gives the gaps of the other four chambers. The mean of the
five gaps is 29.6\,mm, and they scatter by 1.1\,mm rms around the design value of 30\,mm. The design
value is set by the aluminum frame that acts as the spacer, while the cathode foil is mounted on a drift window that is
assembled by hand. We therefore attribute the spread between chambers to the construction of the drift windows. The
gap also varies across the surface of a chamber, from about 27 to about 29\,mm on chamber~A
\TR{T-app:gapsurface}. This variation tilts the drift direction
locally, and the map of the drift direction corrects for it (\cref{sec:angle}).''',
         migrate=True,
         note="The gaps of chambers B to E, their agreement with the geometric gaps and the cells of 100 mm go to "
              "the TR. The 25 % goes: Section 4 gives the improvement by the map as 23 %."),
    dict(id='4', title='Section 5.2, the dry-gas velocity',
         start=r'These velocities are not consistent with dry Ar/iC$_4$H$_{10}$',
         end=r'which is 38\,\% lower than the dry-gas value.',
         new=r'''These velocities are not consistent with dry Ar/iC$_4$H$_{10}$. At 248\,V/cm the
measured timing velocity is 25.2\,\textmu m/ns, which is 38\,\% lower than the 40.9\,\textmu m/ns that
Magboltz~\cite{Biagi1999} gives for the dry gas.''',
         note="One dry-gas value instead of two. The dotted curve of Figure 11 shows the rest."),
    dict(id='5', title='Section 5.3, where the water comes from',
         start=r'(\crefp{fig:drying}{c}; correlation 0.976)',
         end=r'so we expect the window to dominate.',
         subs=[(r'; correlation 0.976', ''),
               (r'Plastic gas tubing also lets water through, but the tube between chambers D and C is short, so we expect the window to dominate.', '')],
         migrate=r'The excess of water over the plateau follows the same shape in time in chambers C and D, with a correlation of 0.976. Plastic gas tubing also lets water through, but the tube between chambers D and C is short, so we expect the window to dominate.',
         note="The correlation coefficient and the sentence on the tubing go to the TR."),
    dict(id='6', title='Section 5.3, the consequence',
         start=r'The changing water content has a practical consequence',
         end=r'can change by a factor of two overnight.',
         new=r'''The water content is at the percent level and can change by
a factor of two overnight.''',
         note="The sentence that announces the consequence goes. The consequence follows directly."),
    dict(id='7', title='Section 5.4, the oxygen fit',
         start=r'To describe this we use the same Magboltz model',
         end=r'On the bench the same model needs no oxygen.',
         new=r'''A Magboltz model of the drift column, in which only the water and oxygen contents are fitted, follows the two
falling drift columns with
$210\pm50$\,ppm of oxygen in the CF$_4$ mixture and 230 to 460\,ppm in the CO$_2$ mixture. With the same water content
and no oxygen, the model column stays flat and does not describe the data (\crefp{fig:attach_charge}{b, c}).''',
         note="The ingredients of the model are in the caption of Figure 13 and in the TR. \"On the bench the same "
              "model needs no oxygen\" repeats the start of the paragraph (the column of chamber A is flat)."),
    dict(id='8', title='Figure 13, caption',
         start=r'(b, c) The two beam columns with the gas model (solid).',
         end=r'because the drift is slower in these mixtures.',
         new=r'''(b, c) The two beam columns with the gas model (solid) \TR{T-app:attachmentfit}. The
  water is set by the length of the column shown, and the oxygen is fitted to columns at lower drift fields, which are
  not shown (230 and 460\,ppm of O$_2$, respectively). Dashed: the same water with no oxygen.''',
         migrate=r'The gas model of the two beam columns contains Magboltz drift, diffusion and attachment, the response of the electronics measured on the bench, the geometric drift gap of 28.6\,mm and a free time offset and amplitude. The columns last longer in the beam because the drift is slower in these mixtures.',
         note="The list of what the model contains goes to the TR, with the remark that the columns last longer in "
              "the beam."),
]
