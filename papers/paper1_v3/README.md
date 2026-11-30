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

## Where the v2 text went

| v2 | v3 |
|---|---|
| 1 Introduction | 1 Introduction |
| 2 What the tracker must deliver | 1.1, text unchanged |
| "This paper" paragraph | 1.2, with the new Table 1 (requirement, measured, section) and a new outline |
| 3 Design and construction | 2 The chambers. The layer-by-layer "Chamber layout" text went to the report (2.1 there); here a short text and the new Table 2 (parameters). The production table came in from the old Appendix A |
| 4.1 Cosmic bench, 4.3 Reconstruction, 4.5 Chambers and data | 3 |
| 4.2 SPS H4 beam (text, run table) | Appendix D (beam test), next to the beam results. Two paragraphs stay in 3.2 |
| 4.4 Definitions | 3.4, as Table 4 plus one paragraph |
| efficiency maps of the five chambers (4.5) | 5.3 |
| 6 Tracking performance | 4, with a new opening paragraph on the two ingredients of the angle |
| 6.1 "Where there is no map" | report, 5.11 |
| 6.2 What the resolution means for a pair | 9.1 |
| 7 Operating point and efficiency | 5 |
| 9.1 On muons (δ-rays) and its event displays | 5.5 |
| 8 Two particles in one chamber | 6 |
| 5 Drift velocity, drift gap and gas | 7, text unchanged |
| 10 The chamber as built | 8, text unchanged |
| 9.2 On electrons, 9.3 What the forward model leaves out | 9 From muons to electrons, with a new opening paragraph |
| 11 Conclusions | 10 |
| A Construction details | report 2 (the material table is Appendix A here, the production table is in 2.4) |
| B Efficiency | Appendix B |
| C Discharges and currents | report 3 |
| D Stability, and timing in detail | report 4 |
| E The bow: details | Appendix C |
| F The mesh and the cathode of chamber A | report 5 |
| G The beam test of chamber E | Appendix D |
| H Material moved out of the body | report 6, parked (Paper IIa, the report, or cut) |

New text in v3: Table 1 and the outline (1.2), the layout paragraphs and Table 2 (2.2), the two SPS sentences (3.2),
Table 4 (3.4), the opening paragraphs of Sections 4 and 9, and one pointer sentence in design choices (1) and (4).
Every other sentence is the v2 text. Each changed section starts with a `\sectionstate` note that says what moved.

## Length (clean builds)

| | v2 | v3 | report |
|---|---|---|---|
| total pages | 68 | 53 | 19 |
| body | 37 | 37 | |
| appendices | 28 | 13 | |
| angular resolution on page | 18 | 14 | |
| single-track efficiency on page | 24 | 22 | |

The body has not become shorter, because v3 only moves text and adds three tables. The proposal's 31 pages need cuts in
text that is marked ready, which were left for Dylan to decide. The candidates, all in front of the first result:

1. Section 1: the paragraph "What the measurement needs" and Section 1.1 say the same thing twice (about 0.5 page).
2. Section 1.1: the point-source and extended-source estimates could be half as long (about 1 page).
3. Section 2.1: the history behind design choice (3) could go to the report (about 0.3 page).
4. Section 3.1: the paragraph on how the pointing resolution varies belongs with the position resolution in 4.2.

## Open

- Gas before or after the performance sections: v3 has it after. Moving Section 7 in front of Section 4 is a change of
  two lines in `main.tex` plus the opening paragraph of Section 4.
- Appendix C (bow details, 3 pages) could be cut to its referee checks, with the rest in the report.
