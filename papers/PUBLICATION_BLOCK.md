# Publication block: Paper I and the technical report

**Status: BLOCKED since 2026-12-20, by Dylan.** "Put a block on the paper (don't publish, though can still work) until we
resolve it."

**What is blocked:** submitting, posting or publishing `paper1_v5/` or `paper1_techreport/` (JINST, arXiv, a public page).
**What is not blocked:** writing, reviewing, building, and pushing to Overleaf.

## Reason

`3498A_bulk.gbr`, the only bulk-mask file we have, is not the mask of chambers A to E. It has pillars of 0.6 mm on a square
4.68 mm grid. The tracks show a triangular grid with a spacing of 4.49 to 4.50 mm in all five chambers
(`detector_rnd/pillars/report.html`, ledger §0c).

## Text that depends on it

| where | what it says now |
|---|---|
| `paper1_v5/sections/02_chambers.tex`, `tab:parameters`, row "pillars" | 0.6 mm on the bulk mask, on a 4.68 mm grid |
| `paper1_techreport/sections/T2_design_production.tex`, paragraph "The pillars are 0.6 mm ..." | the same, 1.3 % of the active area, "2 to 4 %" with the photo sizes, and the comparison of the photos with the mask |
| same file, X-asymmetry paragraph | "the bulk pillars are also excluded". That test (October, MX17_Geant FOLLOWUP §16 B) used only the 4.68 mm square grid, so it has to be repeated on the triangular grid or the sentence removed |

The older versions (`paper1_v2/`, `v3`, `v4`) carry the same text. They are superseded and were not changed.

Suggested table row: "on a triangular grid with 4.5 mm spacing (measured with tracks); mask diameter to be confirmed".

## To do together with the corrected pillar text (Dylan, 2026-12-26)

Paper I, Section 4 ("What it is compared with"): add that the pillars explain part of the resolution. Dylan decided to add it when the
mask question is settled, and not before. The proposed wording is hunk 2 of `paper1_trim/moved_to_writing_page/P1_S04_angle.review.json`
(18 to 28 % of the squared remainder; grid 4.49 mm, effective diameter 1.25 mm for A and 1.43 mm for B).

## What resolves it

1. Stephan tells us which mask film was used in June 2026, with its dot diameter and spacing (email planned for 2026-12-21).
2. The three places above are corrected, and the ledger, the spec page and the Geant4 header follow.
3. Dylan lifts the block. Then delete the `\@fpheader` line marked "PUBLICATION BLOCK" in both
   `main.tex`, the section in `CLAUDE.md` and this file's status.

If Stephan cannot find the mask, the paper can still quote the measured grid and the effective diameter. That is also
Dylan's decision.
