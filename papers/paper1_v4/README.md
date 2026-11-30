# Paper I, v4: the v3 order with the prose reduced (2026-11-30)

`papers/paper1_v3/` has the full text in the new order. This folder is the same order with the text cut and, in a few
places, rewritten shorter. `papers/paper1_v2/` is still the version on Overleaf, and nothing here is linked to it.
Build as for v3 (`papers/paper1_v3/README.md`); v4 and the technical report read each other's `.aux`.

## Length (clean builds)

| | v2 | v3 | v4 |
|---|---|---|---|
| total pages | 68 | 52 | 46 |
| body | 37 | 35 | 29 |
| appendices | 28 | 16 | 15 |
| figures in the body | 21 | 22 | 19 |
| angular resolution on page | 18 | 12 | 12 |
| gas figures on pages | 14-17 | 16-19 | 15-18 |
| technical report, pages | | 20 | 24 |

## How the text was reduced

Most of the reduction is deletion. A kept sentence is the v3 sentence, unchanged. New wording is limited to the places
listed under "Rewritten". Sections 2, 3 and 11 are unchanged from v3. Each changed section starts with a
`\sectionstate{partial}{v4 ...}` note. `CUT_CHECK.txt` lists every number, reference and drafting box that v3 has and
v4 does not (output of `papers/check_rewrite.py`, section by section).

### Moved to the technical report (its Section 7, v3 wording)

| what | v4 keeps | report |
|---|---|---|
| position resolution: the full measurement, the two-chamber check of the pointing resolution, the figure | two paragraphs, no figure (8.1) | 7.3 |
| the fringe field at the x sides: the three effects in full, the field cage, the figure | two paragraphs, no figure (9.2) | 7.5 |
| two-particle event displays (figure) | the three configurations as a list (7.2) | 7.2 |
| time resolution and the size of the signal (gain scan) | one supporting measurement (8.3) | 7.4 |
| angular resolution of chambers B to E: conditions of each measurement | the five resolutions (4) | 7.1 |

### Cut (still in v3)

- Section 1: two sentences on the air scattering in "Why a compact TPC" (they are in 1.1).
- Section 4: the run-by-run numbers with the bow correction alone, the chi2 of the Gaussian core, s68 against sigma.
- Section 5: three sentences that repeat the captions (the lower limit at 177 V/cm, the gaps of Run 1 and Run 2).
- Section 6: the 91-94 % range of chamber A, the best voltage of each chamber, the chi2 of the angle bins and the
  edge-zone explanation of the Y difference, the strip counts and the rate remark of the δ-ray classes, the paragraph
  that repeats the tail of the angular resolution, and the figure of four events that are not one straight track
  (the same displays are in Appendix B).
- Section 7: the detail of what the joint fit leaves unsplit, the cost function of the reconstruction (96.6 %), the
  empty-partner check of the overlay, the single-track resolution inside pairs.
- Section 9: the derivation sentence of the drift-direction offset, the "more than two standard deviations in eight
  views" of the cluster width, the paragraph that separates the fringe from the bow (in the report).
- Section 10: two sentences that repeated the new opening of the section.

### Rewritten

- Section 1.1: the point-source and extended-source argument is one paragraph that reads its numbers off Figure 2.
- Section 4 (angular resolution): the same sentences in a shorter order. "Four properties" became three, and the
  correction of the drift direction is told once, with the map.
- Sections 8.1 and 9.2: the summaries that replace the text moved to the report.
- A few joining sentences where a cut left a gap.

## What is still long

The first 11 pages (introduction, chambers, bench and data) are as in v3. Appendix B (efficiency, 7 pages with two
pages of event displays) and Appendix C (bow, 3 pages) are untouched. Moving the event displays and the bow detail to
the technical report would take about 5 more pages out of Paper I.
