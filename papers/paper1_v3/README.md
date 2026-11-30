# Paper I, v3: reordered, with a companion technical report (2026-11-30)

A reordered copy of `papers/paper1_v2/` (the version on Overleaf, which this does not change). The proposal and the
survey of similar papers behind it: `papers/paper_split_decision/PAPER1_ORGANIZATION_2026-11-30.md`.

- `papers/paper1_v3/` is Paper I. Results come before the gas and the as-built sections.
- `papers/paper1_techreport/` is the technical report (target: JINST Technical Report). It holds the old appendices
  A, C, D, F and H, and it is where the long account of the design and the production (Stephan, with photographs) goes.

Neither folder is linked to Overleaf. Both use the figures and `refs.bib` of `paper1_v2`.

## Build

The two documents refer to each other's section numbers through the `xr` package, so each needs the other's `.aux`:

    cd papers/paper1_v3 && pdflatex main && bibtex main
    cd ../paper1_techreport && pdflatex main && bibtex main && pdflatex main && pdflatex main
    cd ../paper1_v3 && pdflatex main && pdflatex main

A clean read without the drafting notes: `pdflatex -jobname=clean "\def\cleanbuild{1}\input{main}"` (after the build
above, with `cp main.bbl clean.bbl`). A reference into the other document is written `\cref*{T-<label>}\ofTR{}` in
Paper I and `\cref*{I-<label>}\ofI{}` in the report.

## Order of v3 (second pass, 2026-11-30)

Dylan's feedback on the first v3: the efficiency maps early for context, then the angular resolution and the drift
velocity as soon as possible; the rest matters less. The material figure out of the body, the definitions at first use,
and a list in place of Table 1.

| section | content | starts on page | main figures |
|---|---|---|---|
| 1 | Introduction, 1.1 requirement, 1.2 this paper (list of results against the requirements) | 1 | 1, 2 |
| 2 | The chambers: design choices, layout with the parameter table, production summary | 5 | 3 |
| 3 | Cosmic bench, reconstruction, the five chambers and their data sets | 8 | 4, 5, **6 efficiency maps (p. 12)** |
| 4 | Angular resolution | 12 | **7 (p. 13)** |
| 5 | Drift velocity, drift gap and gas | 15 | **8, 9, 10, 11 (p. 16-19)** |
| 6 | Operating point and efficiency, with the δ-rays | 19 | 12, 13, 14 |
| 7 | Two particles in one chamber | 24 | 15, **16 pairing**, 17 |
| 8 | Position and time resolution, and the gain | 27 | 18, 19 |
| 9 | The chamber as built: bow and edges | 30 | 20, 21 |
| 10 | From muons to electrons | 33 | 22 |
| 11 | Conclusions | 35 | |
| A | Material of a chamber (text, figure and table) | 36 | 23 |
| B | Efficiency: definition and loss classes | 38 | |
| C | The bow: details | 45 | |
| D | The beam test of chamber E, with the SPS setup | 48 | |

In v2 the efficiency maps were on page 13, the angular resolution on page 18 and the gas figures on pages 14 to 17.
In the first v3 the gas figures were on pages 28 to 31.

The angular resolution comes before the gas section. The other order (gas first) is a swap of two lines in `main.tex`
plus the opening paragraph of Section 4.

## Where the v2 text went

| v2 | v3 |
|---|---|
| 1 Introduction | 1 Introduction |
| 2 What the tracker must deliver | 1.1 |
| "This paper" paragraph | 1.2, as a bulleted list of results against the requirements, with a new outline |
| 3 Design and construction | 2 The chambers. The layer-by-layer "Chamber layout" text went to the report (2.1 there); here a short text and the new Table 1 (parameters) |
| 3.3 Material in front of the measurement, with its figure | Appendix A, with the material table. Three sentences stay in 2.2 |
| 4.1 Cosmic bench, 4.3 Reconstruction, 4.5 Chambers and data (with the efficiency maps) | 3 |
| 4.2 SPS H4 beam (text, run table) | Appendix D (beam test), next to the beam results. Two paragraphs stay in 3.2 |
| 4.4 Definitions | removed as a section. View and voltages are defined in 2.1 and 2.2, matched and interior in 3.4, s68 and angle scale in 4 |
| 6.1 Angular resolution | 4, a section of its own, with a new opening paragraph on the two ingredients of the angle |
| 6.1 "Where there is no map" | report, 5.11 |
| 6.2 What the resolution means for a pair | 10.1 |
| 5 Drift velocity, drift gap and gas | 5 |
| 7 Operating point and efficiency | 6 |
| 9.1 On muons (δ-rays) and its event displays | 6.5 |
| 8 Two particles in one chamber | 7 |
| 6.3 Position, 6.4 Time, 6.5 Gain | 8 |
| 10 The chamber as built | 9 |
| 9.2 On electrons, 9.3 What the forward model leaves out | 10 From muons to electrons, with a new opening paragraph |
| 11 Conclusions | 11 |
| A Construction details | report 2 |
| B Efficiency | Appendix B |
| C Discharges and currents | report 3 |
| D Stability, and timing in detail | report 4 |
| E The bow: details | Appendix C |
| F The mesh and the cathode of chamber A | report 5 |
| G The beam test of chamber E | Appendix D |
| H Material moved out of the body | report 6, parked (Paper IIa, the report, or cut) |

New text in v3: the list of results and the outline (1.2), the layout paragraphs and the parameter table (2.2), the two
SPS sentences (3.2), the definitions written at first use, the opening paragraphs of Sections 4, 8 and 10, and one
pointer sentence in design choices (1) and (4). Each changed section starts with a `\sectionstate` note that says what
moved.

## Length (clean builds)

| | v2 | v3 | report |
|---|---|---|---|
| total pages | 68 | 52 | 20 |
| body | 37 | 35 | |
| appendices | 28 | 16 | |
| efficiency maps on page | 13 | 12 | |
| angular resolution on page | 18 | 12 | |
| drift velocity figures on pages | 14-17 | 16-19 | |
| single-track efficiency on page | 24 | 20 | |

## Cuts of 2026-11-30 (Dylan agreed)

The first build of v3 only moved text. These cuts followed, all in front of the first result. Together they remove
about 750 words, which is one page. The v2 wording is in `papers/paper1_v2`, or in the report where noted.

1. Section 1, "What the measurement needs": 196 to about 110 words. The figures of merit, the position and time
   remarks and the energy asymmetry are said in Section 1.1.
2. Section 1.1: the point-source and extended-source paragraphs, 348 to about 220 words. Every number that a later
   section uses is kept (0.25, 1.1, 1.7, 1.3, 2.2, 3.8, 2.4 degrees; 7 mm). Dropped: 0.13 MeV of mass, the 5 and 11 mm
   crossover sizes at 16 and 4 MeV, the examples of extended sources. The closing pointer paragraph was removed.
3. Section 1.2: the list of results was reduced to what Table 1 does not say.
4. Section 2.1, design choice (3): 232 to about 95 words. The full text is Section 2.2 of the report.
5. Section 2.4, production: two paragraphs stay. The full text and the production table are Sections 2.5 and 2.7 of
   the report.
6. Section 3.1: the paragraph on how the pointing resolution varies moved to the position resolution (4.2).

The pages in front of the first result hold three figures and two tables besides the text. A further gain needs a
decision on content, for example a smaller Figure 2 or a shorter Section 1.1.

## Open

- Angular resolution before the gas section, or the gas section first (see above).
- Appendix C (bow details, 3 pages) could be cut to its referee checks, with the rest in the report.
- Appendix H of v2 is parked in the report (Section 6): Paper IIa, the report, or cut.
