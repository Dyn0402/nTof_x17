# Paper I technical report (target: JINST Technical Report)

Companion of Paper I v5 (`papers/paper1_v5`). It holds the long material that Paper I cites as "Section N of the
technical report": design and production, readout electronics, material, discharges and currents, stability and
timing, and the surfaces of chamber A.

- Template: JINST (`jinstpub.sty` + `JHEP.bst`, the files of the official Overleaf template, copied from
  `papers/mpgd26_proceedings`). The newtx fonts it needs were installed in `~/texmf` on the desktop on
  2026-12-16 (`tlmgr --usermode` from the TeX Live 2023 archive, plus the font files of the current CTAN `newtxtt`, whose
  map has the `zerostyle=e` font that the 2023 package lacks). Without them `main.tex` falls back to
  `jinstpub-local.sty` (Times via mathptmx, no PDF/A). On Overleaf `jinstpub.sty` is used as is.
- Cross-references to Paper I go through `xr` to `../paper1_v5/main.aux`: build v5 first. Labels of Paper I are
  prefixed `I-`, and v5 cites labels of the report with `T-`.
- Figures and the bibliography come from `../paper1_v2` (`figures/`, `refs.bib`) and `../paper1_v5/local.bib`.
- Clean read without drafting boxes: `cp main.bbl clean.bbl && pdflatex -jobname=clean "\def\cleanbuild{1}\input{main}"`.

2026-12-16: converted to the JINST template; new sections on the readout electronics (`T2b_readout.tex`) and the
material (`T2c_material.tex`, `material_table.tex` from `paper1_v2/figs/out/material_stack_table.tex`); in Section 2 the
HV contact (photo from Stephan pending), no silver paste, the passivation, window and back foil, the strips (486 on
780 µm) and the sheet resistance from Stephan's notebook against the charge spread (Section 2.5).
