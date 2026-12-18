# Paper I, v5: v4 with Sections 1 to 3 shortened (2026-12-01)

**v5 and the technical report are the working Paper I (Dylan, 2026-12-16).** v2 on Overleaf is frozen. v5 and the
report are not on Overleaf yet. Build both together, since each cross-references the other (`xr`): pdflatex v5, then
the report, bibtex each, then pdflatex twice each.

## Changes of 2026-12-17 (Dylan's notes in the hub note "Paper I v5 Feedback")

Goal: keep only the vital points in the body; the rest goes to an appendix or the technical report. Figures whose
layout changed have a new id, so the frozen v2 keeps its own (`bow`, `pairing`, `two_track_separation`, `gas_scatter`).

- Fig. 6(b) (`setups`): the 0 / 1155 / 1370 mm marks sit on the beam line; the separate z axis is gone (0.39 in shorter).
- Section 6.4 and Fig. 15 (`loss_budget`): the loss breakdown and the figure are Appendix A.3 (`app:singleloss`), text
  unchanged. The body keeps the efficiency, a five-sentence summary of the losses and the angle uniformity.
- Fig. 16 (`pairing_v5`): the charge and time discriminants side by side in the bottom row; labels in reading order.
- Fig. 17 (`two_track_separation_a`): panel (a) alone in the body. Panels (b), (c) and their paragraph are technical report
  `app:twotrackdetail`.
- Section 8.3 and Fig. 18 (`gain_scan`): technical report `app:gainscan` (before `app:gaintime`). The body keeps four
  sentences at the end of 8.2.
- Fig. 19 (`bow_map`): the map and profiles of chamber A; the dish depths and the w0 closure are Appendix B
  (`bow_depths`, `fig:bowdepths`).
- Fig. 12 (`gas_drying`): colours checked, unchanged (C orange triangle, D pink diamond, as in every other figure).
- Fig. 20 (`gas_scatter_g4`): Geant4 (option4) in 30 mm of the bench gas instead of the Highland toy at 28.2 mm; true-scale
  paths; panel (c) dropped. Section 10.2 rewritten. Open: bench gas or n_TOF gas (`\askDylan`).
- Fig. 13 (`attachment_charge_tmpl`): same look, fit fixed (Dylan: the old overlay looked overfitted). No fitted shaper
  (bench-measured electronics), the geometric gap 28.6 mm, and the drawn beam columns are predictions (O₂ from the lower
  fields). O₂ quoted as 210 ± 50 ppm (CF₄) and 230–460 ppm (CO₂, the two views disagree), with the Magboltz-scale caveat.
  The defence (model-free loss rate at three fields, undershoot, bench limit, X vs Y) is technical report
  `app:attachmentfit` with `attachment_rate`. Appendix A3 `fig:attach` is now `attachment_tmpl` on the same fit.
  Analysis: `rerun/paper1_attach/README.md`.

Result: the body ends on page 35 of the clean build (37 before); the total stays 53 pages because the appendices grew.

## Changes of 2026-12-16 (after the meeting with Stephan on 2026-12-15)

- JINST template (`jinstpub.sty`, `JHEP.bst`; the newtx fonts are in `~/texmf` on the desktop, else the build falls back to
  `jinstpub-local.sty`). Abstract and keywords are in the preamble. Clean build 53 pages in the JINST layout (45 before).
- Authors: Neff (INFN LNL, where Dylan will be at submission); Aune, Mandjavidze, Dannely-Lamborion, Papaevangelou (CEA).
  Acknowledgements: one file, `../paper1_techreport/sections/acknowledgements.tex`, input by both documents.
- Section 2: the schedule made two choices (resistive strips, DREAM); why the y ends are passivated (~41 squares, ~100 MΩ
  between the HV contact and the mesh); the modular board and multiplexing (not used, because of the gamma flash); DREAM
  not built for a TPC; window and back foil 60 µm Mylar + 0.2 µm Al facing away; strips 486 on 780 µm, 10 µm, ~3–4 MΩ/□.
- Material: new Section 2.3 with three panels (`material_pies`, from `paper1_v2/figs/make_material_pies.py`): x/X0 in front
  of the drift gas (0.11 %, 59 % cathode copper), x/X0 of the whole chamber (0.91 %), and the scattering angle against
  energy. On 2026-12-18 the third panel (it repeated Figure 2(b)) moved to the report as its own figure
  (`material_scatter`, `make_material_scatter.py`: linear axis, the cathode copper alone dashed). The old Appendix A (stack figure, table, discussion) is Section 4 of the report. `sections/A0_material.tex` and
  `sections/material_table.tex` here are no longer input.

The chain of versions, each a copy of the one before:

| folder | what it is |
|---|---|
| `papers/paper1_v2/` | the version on Overleaf, shared with Stephan. Not changed by any of the others |
| `papers/paper1_v3/` | the v2 text in the new order, with the long appendices in the technical report. Full text |
| `papers/paper1_v4/` | v3 with Sections 4 to 10 reduced; three figures and their detail moved to the technical report |
| `papers/paper1_v5/` | v4 with Sections 1 to 3 shortened (this folder) |
| `papers/paper1_techreport/` | the technical report (target: JINST Technical Report) |

Build as for v3 (`papers/paper1_v3/README.md`). `CUT_CHECK.txt` lists every number, reference and drafting box that v4
has and v5 does not.

## Length (clean builds)

| | v2 | v3 | v4 | v5 |
|---|---|---|---|---|
| total pages | 68 | 52 | 46 | 45 |
| body | 37 | 35 | 29 | 28 |
| efficiency maps on page | 13 | 12 | 12 | 11 |
| angular resolution on page | 18 | 12 | 12 | 11 |
| gas figures on pages | 14-17 | 16-19 | 15-18 | 14-17 |
| technical report, pages | | 20 | 24 | 25 |

The fifteen cuts remove about 850 words of running text, which is about one page. The estimate given before the work
was 1,350 words and 2.5 pages. The difference is mainly in the reconstruction and the five-chambers paragraphs, where
less could go without losing a statement that a later section uses.

## What changed from v4 (Dylan agreed to the list on 2026-11-30)

Section 1
1. The paragraphs "What the measurement needs", "Why resistive strips" and "Two tracks in one chamber" are shorter, and
   the paragraph headings are gone. "Why a compact TPC" is unchanged.
2. The independent tests of the anomaly are one sentence with the five citations.
3. The track-against-hit paragraph of 1.1 is three sentences before the pointing equation.
4. The "three further results" after the list are cut, and the outline is four sentences.
5. The sentence on perfect chambers and chambers of 2 degrees resolution is cut.

Section 2
6. Design choice (1): the comparison with two layers of strips is one clause, and the via count is in the report.
7. Design choice (4): the expected better resolution across the strips is cut.
8. Design choice (5), readout channels, is cut. The parameter table has the channels. "Five choices" is now "four".
9. The opening is shorter. The µRWELL history and "no time for R&D" are cut.
10. The layout paragraph no longer describes the routing of the strips and the aluminum plate.

The five design choices in their v4 wording are Section 7.6 of the technical report.

Section 3
11. The reason for the 8 mm margin at the y sides moved to the edge section (9.2).
12. The last paragraph of the reconstruction names the ingredients of the model in one sentence and cites the companion
    paper for the description.
13. The two SPS paragraphs are one.
14. The bench paragraph no longer gives the sizes of the scintillators and planes (they are in the caption of the
    setup figure), the strip numbers of the reference planes, or the sPHENIX sentence.
15. Runs 1 and 2 are introduced in one sentence.

## Not done, for a later pass

- Appendix B (efficiency, 7 pages with two pages of event displays) and Appendix C (bow, 3 pages) are as in v2.
- Angular resolution before the gas section is still my choice. Gas first is a swap of two lines in `main.tex`.
- The parked Appendix H of v2 (report, Section 6): Paper IIa, the report, or cut.
- Nothing has been read end to end as a reader would. The joins around the cuts need a pass by Dylan.
