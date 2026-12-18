# Section 2, "The chambers: design and production": suggestions (2026-12-18)

Source: `papers/paper1_v5/sections/02_chambers.tex`. The section has 2,001 words of running text now. With every
suggestion below it has about 1,280 words (−36 %). The plan guessed 970, which was too optimistic: the four design
choices need about 470 words to stay readable. Three optional cuts at the end bring it to about 1,165.

Each suggestion gives the proposed wording as LaTeX, ready to paste, and then what it removes and where that remains.
"TR" is the technical report. `\TR{T-app:x}` is the new short pointer, which prints as "[16, Section 2.2]".

All the figures and Table 1 stay.

**To see the changes word by word, open `papers/paper1_trim/S02_chambers_diff.html`.** It shows the current text with
the removed words in red and the new words in green, with a note above each changed paragraph. The proposed section as
one file is `papers/paper1_trim/02_chambers_proposed.tex`. It compiles in place of `sections/02_chambers.tex`.
The page is made by `papers/paper1_trim/make_diff.py`.

---

## 1. Opening paragraph (159 → 97 words)

```latex
Five chambers were built to the same design. We call them A--E. Chambers A--D were installed at n\_TOF, and chamber~E was
tested in the SPS H4 beam (\cref{sec:setups}). The chambers were designed at CEA Saclay in early 2025. The
readout boards were designed by Bertrand Mehl at the CERN MPT workshop and produced there. The resistive layer and the
bulk Micromegas were made in the bulk laboratory at CEA Saclay. The time from the design to the physics run was about
one year, so every design choice had to use a technique that was already known.
```

Removed: the four sentences that say the schedule chose the resistive strips and DREAM. Both statements stay where the
choice is described: suggestion 4 ("we did not have the time") and suggestion 8 ("because it was available").

## 2. Design choice (1), pads (170 → 145 words)

```latex
\textbf{(1) One readout plane of pads for an equal X/Y charge share.} A chamber has a single readout plane, so this
plane must give both coordinates from the same avalanche. We call the two strip orientations of a chamber its
\emph{views}. The X view measures $x$ and $\tan\theta_x$, and the Y view measures $y$ and $\tan\theta_y$. The usual
way to do this is to read two layers of copper strips, one for each view, and in that layout the two views see the
charge differently. We chose instead a plane of square copper pads, each joined by its own via to an X strip or a
Y strip in the layers below, as in the CAST Micromegas~\cite{Abbon2007CAST}. The pads alternate between the two views
in a checkerboard (\crefp{fig:chamber}{c}). Both views therefore collect the same charge, and we use this equality to
pair the views (\cref{sec:twoparticle}).
```

Removed: "The cost of this choice is one via per pad" (Table 1 and the caption of Fig. 3 say it; TR Sections 2.3 and
9.9 give the count of 262,144 vias). The two pointers to Sections 7.1 and 7.3 are one pointer to Section 7.

## 3. Design choice (2), resistive Micromegas in TPC mode (110 → 64 words)

```latex
\textbf{(2) A resistive Micromegas in TPC mode.} The resistive layer protects the chamber against discharges, which a
pulsed, high-intensity facility makes likely. The resistive layer also spreads the charge of each avalanche along the
resistive strips, so the reconstruction must include this spreading (\cref{sec:reco}). With the spreading included,
the view read along the resistive strips is not systematically worse than the other view (\cref{sec:angle}).
```

Removed:
- "On the bench a discharge costs no measurable dead time." Section 6.2 gives this result with its number.
- The two sentences on the mixing of drift depths and the bias of hit times. Section 3.3 explains this, and cites
  Paper III there.

## 4. Design choice (3), strips and not a uniform layer (120 → 92 words)

```latex
\textbf{(3) Resistive strips rather than a uniform resistive layer.} A uniform resistive layer was the first choice,
since it treats $x$ and $y$ the same. However, the boards with a uniform layer drew current through local ``hot
spots''. A uniform layer can be made to work, but we did not have the time to develop it before the physics run. We
therefore used resistive strips, as in the ATLAS NSW and CLAS12 Micromegas~\cite{Alexopoulos2011,Acker2020MVT}. The
strips are 486\,\textmu m wide on a 780\,\textmu m pitch, which is the pitch of the pads
\TR{T-app:resistivechoice}.
```

Removed: why the hot spots appear (the resistance between the HV contact and the layer under the mesh is too small),
and how strips solve it (fed at two ends, covered next to the contact). TR Section 2.2 has both in full. Choice (4)
below still says why the ends are covered. "The gaps lie over the pad centers" is in the caption of Fig. 3.

## 5. Design choice (4), strip direction and passivation (230 → 167 words)

```latex
\textbf{(4) Strip direction and passivation.} The resistive strips run along $y$, and the HV reaches each strip
through a copper contact at each of its two $y$ ends. If the mesh were above the strip right next to this contact,
the resistance between the HV contact and the mesh would be small. For this reason the photoresist of the bulk covers
each strip over about 20\,mm next to each contact. We call the covered part of a strip \emph{passivated}. The
passivated bands remove about 10\,\% of the active area (\crefp{fig:chamber}{b}). The orientation of the strips was
chosen mainly for where that loss falls. It falls at the top and bottom of the chamber, and not on the sides that
face the neighboring chambers at n\_TOF. In $x$ the first and last resistive strips carry no HV, so the strips need
no passivation there and the chamber is active up to its $x$ sides. The price is a fringe of the drift field at these
two sides (\cref{sec:edge}).
```

Removed, all in TR Section 2.2 ("Passivation") and Section 9.9:
- what a small resistance would cause (a large discharge current, a steady current through a weak spot);
- "about 40 squares, of the order of 100 MΩ";
- the widths of 18.0 and 18.7 mm on chamber A.

The open box "Keep the number, or say only a large resistance?" is no longer needed in the paper. The TR quotes 120
to 160 MΩ.

## 6. Layout, first paragraph (125 → 96 words)

```latex
\Cref{fig:cad} shows a complete chamber, from outside and cut open. \Cref{fig:chamber} shows a chamber in section, the
readout board from above and the pads and strips of the board in three dimensions. \Cref{tab:parameters} lists the
main parameters of a chamber. A lepton from the target crosses, in this order, the entrance window, a 5\,mm gas gap,
the drift cathode, the drift gap, the mesh, the amplification gap and the readout board. The readout board is glued
onto 5\,mm of Rohacell, and a foil of the same kind as the window closes the back of the chamber.
```

Removed: the material of the window (60 µm Mylar, 0.2 µm of aluminum on the outer side), which is a row of Table 1,
and "the chamber gas flows through the 5 mm gas gap", which is in TR Section 2.1.

## 7. Layout, second paragraph (voltages): no change

It defines the three voltages and the drift field, which every later section uses.

## 8. Readout cards and DREAM, two paragraphs become one (205 → 132 words)

```latex
The 512 X strips and the 512 Y strips end on contact pads at two edges of the board, and a readout card is pressed
onto each group of pads. The cards can read every strip, or join two or four strips onto one electronics channel.
We did not use this option, because the gamma flash at n\_TOF can put many strips above threshold in one event. All
the data in this paper were taken with every strip read, which is 1024 channels per chamber
\TR{T-app:readout}. The strips are read by the DREAM front-end electronics~\cite{Flouzat2014DREAM}, which sample the
signal of each strip every 60\,ns. DREAM was designed for the Micromegas trackers of CLAS12~\cite{Acker2020MVT}, and
not for a TPC. We used it because it was available at Saclay when the chambers were built.
```

Removed:
- "The readout board was built to be modular", the definition of the word "multiplexing" (it is not used again in
  the text; Table 1 says "no multiplexing"), and how multiplexing reduces the channels. TR Section 3.1 has all of it.
- "As this paper shows, it serves the TPC mode well." Your box asked whether to tone it down. TR Section 3.2 keeps it.
- The distance of the electronics (1.5 to 2 m) and the capacitance of the strips and cables. TR Section 3.3.

If "multiplexing" goes from the text, the last row of Table 1 should read "1024 channels (every strip read)".
The box "M1 cards on all five chambers on the bench and on chamber E at the SPS?" still applies to this paragraph.

## 9. Sheet resistance (190 → 97 words)

```latex
We measured the sheet resistance of the resistive strips of chamber~A in two ways. A probe reading of its board
before the bulk gives $4.7\pm0.9$\,M$\Omega/\square$. The speed at which the charge of an avalanche spreads along
the resistive strips in the data gives $4.0\pm1.0$\,M$\Omega/\square$. The two values agree within their
uncertainties. The production records do not say which board went into which chamber, so the board of chamber~A is
identified by an inference from these records. From the charge spread, the sheet resistance of the five chambers
ranges from 2.3 to 5.6\,M$\Omega/\square$ \TR{T-app:rhos}.
```

Removed, all in TR Section 2.5: the probe of two bars, the three readings of the charge spread, the common ratio of
0.77 and its 16 %. I kept the sentence on the inferred match, because without it "the board of chamber A" reads as a
record.

## 10. Active area (25 → 0 words)

The two sentences repeat Table 1. I suggest the table row carry the uncertainty:
`active area ($x\times y$) & $399.4\times(359.9\pm1.8)$\,mm$^2$`. TR Section 2.1 has the two sentences and the box on
how 359.9 ± 1.8 mm was obtained.

## 11. Material (300 → 196 words)

```latex
The chambers are meant as low-material trackers. What matters most is the material in front of the drift gas, since it
scatters the lepton before its direction is measured. \Cref{fig:pies} shows this material and the material of the
whole chamber in radiation lengths ($x/X_0$).

In front of the drift gas the chamber has 0.11\,\% of a radiation length (\crefp{fig:pies}{a}). The copper of the
drift cathode is 59\,\% of it. This material deflects an 8\,MeV electron by 2.2\textdegree{} rms in each projection
\TR{T-fig:frontscatter}. At n\_TOF, the 200\,mm of air between the target and the chamber raise the total to
0.17\,\% of a radiation length and the deflection at 8\,MeV to 2.9\textdegree. We compare this scattering with the
resolution of the chamber in \cref{sec:pointing}.

The whole chamber, from the window to the back foil, is 0.86\,\% of a radiation length (\crefp{fig:pies}{b}). The
readout board is about 70\,\% of it. The board lies behind the drift gas, where the track has already been measured.
It matters only through particles that scatter back into the drift gas, and in a Geant4 simulation of a chamber these
are 0.5\,\% of the events for electrons and positrons of 2 to 18\,MeV \TR{T-app:material}.
```

Removed:
- The deflections at 4 and 16 MeV (4.2° and 1.1°). They were not in the text of the TR, so I added them to TR
  Section 4. Fig. 2(b) of the paper shows the dependence on the energy.
- "Below about 18 MeV the scattering is larger than the 1° that the chamber resolves", and the conclusion that the
  scattering limits the measurement. TR Section 4 has both. In the paper this conclusion belongs to Section 10.1, and
  I will keep the 18 MeV there when we do Section 10.
- "The window and the cathode Kapton make up most of the rest" and "most of that is the copper of the pads, strips
  and vias". The pies show both.
- "For a patterned layer, $x/X_0$ is averaged over the pattern." I suggest adding these words to the caption of Fig. 5.

## 12. Production (152 → 114 words)

```latex
The CERN MPT workshop produced the readout boards. At Saclay each board then went through four steps. The resistive
strips were screen printed, cured and lightly sanded, the bulk process laminated the mesh and made the pillars, the
board was tested with HV in a clean room, and the chamber was assembled. The five chambers of this paper were bulked
between 12 and 24 June 2026, and were tested on the cosmic bench in the days that followed. Several of these steps could fail, and with little time to
repeat them the five chambers came out with different defects (\cref{sec:datasets}). The production steps and the
failure modes are described in \TR{T-app:construction}.
```

Removed: "The process works, as chamber A shows", and the list of which chamber has which defect. Section 3.4 gives
that list three paragraphs later, with the efficiency maps. TR Section 2.6 has this paragraph in full.

## 13. Caption of Fig. 3 (361 → 211 words)

Panel (c) carries its own labels (L4 to L7, the lands, "z stretched 4×"), so the caption does not need to repeat them.

```latex
  \caption{A chamber. (a) Cross-section through the center of the active area, $z$ to scale and $x$ cut off on the right
  (the chamber is 440\,mm wide): window, gas gap, drift cathode, the drift gap with an inclined muon whose ionization
  electrons drift to the mesh, the readout board, Rohacell, back foil and the aluminum plate. (b) The readout board
  from above, from the production Gerber files: $512\times512$ pads, the Y strips running along $y$ to two connectors on
  the $+y$ edge and the X strips along $x$ to two connectors on the $+x$ edge. The resistive strips run along $y$ (faint
  lines, one in 25 drawn) and are passivated at their ends (hatched). (c) Four by four pads at the center of the board,
  from the mesh down to the lowest copper layer, drawn in 3D from the same Gerber files with $z$ stretched 4 times.
  Each layer above the pads starts one pad row further back, and the glass-epoxy between the copper layers is not
  drawn. Every pad has one plated via, which joins a strip only on that strip's own layer. Pads alternate between the
  two views in a checkerboard. The resistive strips are 486\,\textmu m wide on a 780\,\textmu m pitch, with the gaps
  over the pad centers.}
```

Removed: "33 kV/cm at 490 V" (now in TR Section 2.1, it was not there), the description of the lands and stubs, the
names of the layers, the note on the flattening of the mesh wires, "as seen in microscope photographs of two boards"
(TR Section 2.1), "the edge of the drawing cuts the two outer strips", and "Material: Figure 5".

---

## Optional further cuts (to about 1,165 words)

- **A.** Remove design choice (2) as a numbered choice (−65). The introduction already says that the chambers have
  resistive strips against discharges and that this complicates the reconstruction. The list would have three choices.
  I do not recommend this if you want to keep "The design choices, judged by the data" of Section 11 with four items.
- **B.** Remove the two sentences on what DREAM was designed for and why we used it (−30). TR Section 3.2 has them.
- **C.** Merge the first two sentences of the layout into one (−20): "\Cref{fig:cad} shows a complete chamber, and
  \cref{fig:chamber} shows its section, its readout board and its pads and strips."

## Where every removed detail remains

| detail | remains in |
|---|---|
| the schedule chose strips and DREAM | paper: choices (3) and the DREAM sentence; TR 2.2, 3.2 |
| one via per pad, 262,144 vias | paper: Table 1, caption of Fig. 3; TR 2.3, 9.9 |
| no dead time after a discharge | paper: Section 6.2; TR 5.1 |
| hit-time bias from mixed drift depths | paper: Section 3.3; TR 9.9 |
| cause of the hot spots, how strips solve it | TR 2.2 |
| 40 squares, about 100 MΩ, bands of 18.0 and 18.7 mm | TR 2.2, 9.9 |
| window material, gas flow in the 5 mm gap | paper: Table 1; TR 2.1 |
| modular board, multiplexing cards | TR 3.1 |
| DREAM "serves the TPC mode well", cables, capacitance | TR 3.2, 3.3 |
| probe, three readings, ratio 0.77, 16 % | TR 2.5 |
| active area 359.9 ± 1.8 mm | paper: Table 1 (if the row is changed); TR 2.1 |
| deflection 4.2° at 4 MeV and 1.1° at 16 MeV | TR 4 (**added 12-18**) |
| "below 18 MeV the scattering exceeds 1°" | TR 4; paper Section 10.1 (to keep when we do Section 10) |
| which chamber has which defect | paper: Section 3.4, Table 2; TR 2.6, 2.8 |
| amplification field 33 kV/cm at 490 V | TR 2.1 (**added 12-18**) |
| drawing conventions of Fig. 3(c) | the labels on the figure itself |
