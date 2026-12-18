TARGET = 'paper1_v5/sections/10_electrons.tex'
OUT = 'S10_electrons'
TITLE = 'Paper I, Section 10: proposed shorter text'
INTRO = ("Section 10 derives again what Section 1.1 derived, and its last subsection repeats Sections 6 and 7. "
         "Everything that is removed here is kept in full in a new subsection of the technical report (TR), "
         "\"From muons to electrons: the text of Paper I in full\". The figure stays.")
HUNKS = [
    dict(id='1', title='Opening paragraph',
         start='The results of the previous sections were measured',
         end='it lists the cases that a model of one straight track leaves out.',
         new="""The results of the previous sections were measured with cosmic muons and high-energy beam particles, for which a
straight track is an excellent model. This section discusses what these results mean for the leptons of a few MeV that
the chambers were built for.""",
         note="The three sentences that list the subsections go. The subsection titles follow directly."),
    dict(id='2', title='Section 10.1, the chamber against the scattering in front of it',
         start='\\Cref{sec:requirement} set the requirement of an angular resolution of about one degree.',
         end='as the 20\\,cm of air.',
         new="""\\Cref{sec:requirement} set the requirement of an angular resolution of about one degree. This scale is set by the
scattering of the leptons before they are measured. Chamber~A meets this requirement. To see what this means for a
pair, consider again the symmetric pair at the $^4$He edge, with two leptons of 9.8\\,MeV. The scattering in 20\\,cm of
air alone gives an uncertainty on the opening angle of 2.0\\textdegree. With the resolution of chamber~A,
0.7\\textdegree, the two effects together give 2.2\\textdegree, where a resolution of 1\\textdegree{} gave
2.4\\textdegree{} (\\cref{sec:requirement}). The chamber is therefore not what limits the measurement of the opening
angle.

The same track can be extrapolated back to test whether the particle came from the target. Using
\\cref{eq:pointing}, a track with an angular resolution of 0.76\\textdegree{} (0.69\\textdegree) points back to a
target 230\\,mm away with an uncertainty of 3.0\\,mm (2.8\\,mm). For the leptons these chambers were built to measure,
the multiple scattering in the air and in the entrance foils of the chamber produces a larger uncertainty at the
target at every energy: 4.5\\,mm at 16\\,MeV, 8.8\\,mm at 8\\,MeV and 17\\,mm at 4\\,MeV \\TR{T-tab:material}. For this
reason the material of the entrance foils deserves attention. Below about 18\\,MeV the material of the chamber in
front of the drift gas alone deflects a lepton by more than the 1\\textdegree{} that the chamber resolves
(\\cref{sec:material}), and the 9\\,\\textmu m of copper on the cathode alone scatters the leptons as much as the
20\\,cm of air.""",
         note="Removed: the 1.3° of the two chambers alone, \"a chamber with a better resolution would improve it only "
              "slightly\", the 0.2 % of the pointing variance from the position resolution, and \"here again, the "
              "resolution of the chamber itself is not the limit\". Added: the 18 MeV statement, which Section 2.3 "
              "loses in its own suggestion 11."),
    dict(id='3', title='Section 10.2, the simulation',
         start='The simulation uses Geant4',
         end='its initial direction.',
         subs=[(', which is its most accurate description of multiple scattering at low energy', '')],
         note="The remark on the physics list goes to the TR."),
    dict(id='4', title='Section 10.2, the scattering angles',
         start='An 8\\,MeV electron changes direction by',
         end='by 1.4\\textdegree{} at 3\\,MeV.',
         subs=[(', and they agree with the\nHighland formula to within 4\\,\\%', '')],
         note="The agreement with the Highland formula goes. The caption of the figure says that the thin lines are "
              "the Highland formula, and panel (b) shows the agreement."),
    dict(id='5', title='Section 10.2, the two conclusions',
         start='Two conclusions follow. First, the chamber cannot see this bend.',
         end='a longer path in the gas, and it scatters more.',
         new="""Two conclusions follow. First, the chamber cannot see this bend. For a typical 3\\,MeV electron the path deviates from
its fitted line by only 0.04\\,mm rms, well below the position resolution. The fit is therefore as good as for a muon,
and nothing identifies the event as scattered. Second, the size of the effect is comparable to the resolution of the
chamber itself. For leptons below about 6\\,MeV, the direction of the fitted line in the gas differs from the direction
with which the particle entered by more than the 0.7\\textdegree{} measured on muons (\\crefp{fig:gasscatter}{b}). The
resolution of \\cref{sec:angle} is therefore only the contribution of the detector. We have not combined it with the
scattering in the gas, in the foils and in the air into one resolution. In addition, the simulation covers only normal
incidence. A particle that crosses the gap at an angle has a longer path in the gas, and it scatters more.""",
         note="Removed: the single large scatter that moves the path by more than one strip pitch (about 1 % of the "
              "electrons at 3 MeV), and the sentence that the gas, the foils and the air each add a contribution, "
              "which is merged into the sentence that follows it."),
    dict(id='6', title='Section 10.3, what the forward model leaves out',
         start='\\subsection{What the forward model leaves out by construction}',
         end='recovering these tracks \\TR{T-app:moved}.',
         new="""Two further cases lie outside a model of one straight track, and are not measured in this paper. The first is a
low-energy electron that stops, or scatters through large angles, inside the gap. Such an electron leaves a deposit
that does not span the gap as a column, and the reconstruction does not search for it. The second is a track with a
single hard scatter (a kink), which is fitted with one line.""",
         note="The subsection becomes the last paragraph of Section 10.2. The third case, events set aside as "
              "discharges, goes: its numbers (0.47 %, 0.76 %, 1.0 %) are in Section 6.4 and Appendix A, and the "
              "veto that counts strips per cluster is TR Section 8.4. This also removes the second value of the "
              "edge loss (1.0 % here, 0.9 points in Section 6.4)."),
]
