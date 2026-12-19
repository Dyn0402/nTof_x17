TARGET = 'paper1_v5/sections/03_setup.tex'
OUT = 'S03_setup'
TITLE = 'Paper I, Section 3: proposed shorter text'
TR_HEAD = 'From Section 3 of Paper I (cosmic bench, reconstruction and data)'
INTRO = ("Section 3 was shortened in v5, so the suggestions are small. They remove sentences that only announce a later "
         "section, drawing conventions in two captions, and statements that Section 6.2 makes with its figure. "
         "\"TR\" is the technical report.")
HUNKS = [
    dict(id='1', title='Section 3.1, the reference ray',
         start=r'At the chamber, the reference ray pointing resolution is',
         end=r'These reference planes are MultiGen detectors',
         subs=[(r' (\cref{sec:angle})', ''),
               (r'The pointing resolution grows with the angle and with the $\chi^2$ of the reference track (\cref{sec:position}).', '')],
         migrate=r'The pointing resolution of the reference ray grows with the angle and with the $\chi^2$ of the reference track.',
         note="The sentence on how the pointing resolution grows goes, with the two cross-references. Section 8.1 "
              "uses this dependence where it is needed."),
    dict(id='2', title='Section 3.2, what the beam is used for',
         start=r'The beam data are a cross-check',
         end=r'the runs are described in \cref{app:beam}.',
         new=r'''The beam data are a cross-check
in this paper, and every headline number comes from the cosmic bench. The setup,
the gas mixtures and the runs are described in \cref{app:beam}.''',
         note="The sentence that lists the three later sections which use the beam goes. Each of those sections says it "
              "itself (Sections 4, 5.4 and 8.1)."),
    dict(id='3', title='Figure 6, caption',
         start=r'\caption{The two test setups. (a) The Saclay cosmic bench',
         end=r'The drift window faces upstream.}',
         new=r'''\caption{The two test setups. (a) The Saclay cosmic bench, side view, muons going down ($z$ compressed to 0.24 of
  the transverse scale). The readout is triggered by the coincidence of the top and bottom
  scintillators ($60\times60$\,cm). The four reference planes ($50\times50$\,cm; $z=24$, 144, 1185, 1302\,mm)
  reconstruct each muon independently of the chamber under test ($40\times40$\,cm). The two test slots are at $z=232$
  and 702\,mm.
  (b) The SPS H4 setup, plan view: the beam crosses two uRWELL reference
  trackers ($z=0$ and 1370\,mm) and chamber~E, yawed by 25.4\textdegree{} about the vertical. The drift window faces upstream.}''',
         note="The drawing conventions go (widths to scale, exaggerated thicknesses, schematic scintillator positions), "
              "and so do two statements that the text and Table 2 make (chamber A in the top slot, the tracks cross "
              "the gap at the yaw angle)."),
    dict(id='4', title='Section 3.3, the three parameters',
         start=r'Its start time $t_0$, at which the charge',
         end=r'the point on it where the drift gap begins.',
         subs=[(r'These three parameters define the track in one view: a line in the strip $\times$ time picture and the point on it where the drift gap begins.', '')],
         note="The last sentence restates the three parameters that the paragraph has just introduced."),
    dict(id='5', title='Section 3.4, chambers C and D',
         start=r'\item \emph{Chambers C and D} experience discharges',
         end=r'optimized efficiencies of these boards.',
         new=r'''\item \emph{Chambers C and D} experience discharges over their whole active area (\cref{sec:hvscan}). About two thirds of the reference rays in the maps of these two chambers come from runs at 490--495\,V, where both chambers lose many tracks to discharges. These maps may therefore not be representative of the true optimized efficiencies of these boards.''',
         note="The 17 and 24 % of tracks lost and the better efficiency at lower voltage are given in Section 6.2 "
              "with the scans. Here one cross-reference replaces them."),
    dict(id='6', title='Section 3.4, Runs 1 and 2',
         start=r'Analyzed separately, the two runs agree on',
         end=r'only the drift velocity refitted.',
         subs=[(r'The calibration of the reconstruction was made on Run~1 and applied to Run~2 with only the drift velocity refitted.', '')],
         migrate=True,
         note="The sentence on where the calibration was made goes to the TR."),
    dict(id='7', title='Figure 8, caption',
         start=r'Each map pools all runs of its chamber',
         end=r'the pool includes scan points at lower voltage.',
         new=r'''Each map pools the runs of its chamber at the drift field of its long run (for chamber~A, 70\,470 reference rays).''',
         migrate=True,
         note="The rule for which runs are pooled goes to the TR."),
]
