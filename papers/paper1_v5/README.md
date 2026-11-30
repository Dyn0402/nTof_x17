# Paper I, v5: v4 with Sections 1 to 3 shortened (2026-12-01)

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
