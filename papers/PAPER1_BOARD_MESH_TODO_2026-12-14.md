# Paper I: what the board, insulator and mesh changes of 2026-12-14 touch

The ledger of the changes is `docs/detector_spec/CHANGES_2026-12-14.md`. This page is the audit of Paper I against
it (v2 is the version on Overleaf; v3, v4, v5 and the technical report carry copies of the same text). It lists what
is done and what waits for an answer.

## Result of the audit

Paper I is built on data. Of its 45 figures, 39 come from bench, beam or HV-log data through the reconstruction,
which reads none of the changed numbers. Nothing measured in the paper changes: no angle, position or time
resolution, no efficiency, no gas or gap result, no discharge or current result.

Six figures are drawings or computed from the detector description: `experiment_layout`, `chamber_stack`,
`chamber_stack_a`, `readout_layout_b`, `readout_layout_cd`, `readout_stack_3d`, plus `material_stack` with its table.
The text depends on the description in five places: the design section, the material subsection, the pointing
paragraph of the tracking section, the construction appendix and the bow appendix.

## Done (2026-12-14)

| item | where |
|---|---|
| material table and figure: production board, mesh MS-400/19 at 23 µm | `figs/make_material_stack.py`, `sections/material_table.tex`, `figures/material_stack.pdf` |
| board table (11 layers) and board sentences | `sections/A0_construction.tex`, `sections/03_design.tex`, technical report `T2_design_production.tex` |
| mesh sentence (Asada MS-400/19, 23 µm) | `sections/03_design.tex`, v3 to v5 `02_chambers.tex`, `T2_design_production.tex` |
| bow plausibility paragraph for the 0.50 mm board | `sections/A4_bow.tex`, v3 to v5 `A2_bow.tex` |
| capacitance note (+10 %) | `sections/A6_moved.tex`, `T6_parked.tex` |
| `chamber_stack` panels redrawn with the 0.53 mm board | `figs/make_chamber_stack.py` |

## Done (2026-12-14, evening): the drawings

| figure | result |
|---|---|
| `readout_stack_3d` (Fig. 3(c)) and its 3D page | Mesh redrawn as the Asada MS-400/19 (19 µm wire, 63.5 µm pitch, 23 µm thick, flattening schematic). Labels "kapton" and "FR4" are now "polyimide + prepreg" and "glass-epoxy". |
| `chamber_stack` panel (b) (not used in the paper at present) | Was still the 1.40 mm board with a 70.5 µm insulator. Now the production stack (0.50 mm) and the real mesh. |
| `chamber_stack_a` (Fig. 3(a)), `readout_layout_b` (Fig. 3(b)), `readout_layout_cd`, `experiment_layout`, `setups` | Checked. They depend on none of the changed numbers and are identical to before. |

**Superseded 2026-12-16: drawn 486 on 780 µm, gaps over the pad centers (`docs/detector_spec/RESISTIVE_STRIPS_REWRITE.md`).** Before that,
the resistive strips were drawn 550 µm wide on an 800 µm pitch. Each script has the constants `RS_WIDTH` and
`RS_PITCH` for them.

## Done (2026-12-14, evening): the text audit, in v2, v3, v4, v5 and the technical report

| item | result |
|---|---|
| numbers from `material_stack.json` | Material subsection (0.17 %, 2.9°, air and cathode copper 1.7°), v3–v5 layout paragraph, introduction, requirement and conclusions: all agree with the JSON. The pointing numbers of the tracking section (4.5 / 8.8 / 17 mm) come from `figs/out/pointing.json` (`make_pointing.py`, material in front of the drift gas only), which none of the three changes touches. Unchanged. |
| via barrels | New row of the material table (20 µm of plating assumed, dagger): 334 µm long between the L4 and L7 copper, fill 0.0238, 7.9 µm of copper, 0.055 % X0 (0.042–0.068 % for 15–25 µm). Material behind the drift gas 0.713 → 0.769 % X0. Formula in the docstring of `figs/make_material_stack.py`. Table, JSON, figure and `sections/material_table.tex` (v2–v5) regenerated; the old `\askDylan` replaced by a note on the assumption. |
| glass-epoxy X0 | Kept at 19.4 cm (G10, 33.0 g/cm² at 1.70 g/cm³); the Geant4 FR4 has 16.9 cm. Effect +0.03 % X0 behind the drift gas. Docstring comment and an `\askDylan` where the table is discussed. |
| material behind the drift gas | Three sentences with the Geant4 result (0.6 % returning tracks, independent of the board thickness), with an `\askDylan` to keep or drop, and the caveat of the returning-track flag. |
| construction appendix | The `\askStephan` now says the insulator is solved and not quoted in Paper I; two questions remained (28 µm before or after pressing; what fills the 1.70 mm slot); the slot was settled by Dylan on 2026-12-17 and its question removed. Board table checked row by row against `stackup_3498A/README.md`. |
| "five copper layers" | The board as produced has five copper layers (L8 copper removed); "six" corrected in the design text, the parameter table and the board appendix. |
| simulation of ideal events | The toy of `rerun/model_audit/ws_floor/floor_toy.py` fitted by `wft.reco.fit_plane` (`rerun/model_audit/followups/fd_floor_realism/ladder.py`, `rerun/paper1_floor`). All inputs are data-calibrated bundles or Magboltz and Fischle; no response kernel, no insulator thickness, no Geant4. Unchanged, nothing to rerun. |
| bow appendix | Numbers agree with `MX17_Geant/mechanics/pcb_bow/REPORT.md`. The last sentence now says the overpressure can explain a large part of the dish or all of it, and that a built-in shape cannot be computed. No stiff-board or "third of the dish" statement is left; no hardware check suggested. The technical report has no bow-plausibility passage. |
| capacitance note | Numbers agree with `stackup_3498A/capacitance/REPORT.md`; the note now says the factor against the measured 0.13 copy is about 5–6, not 10, and that the direct coupling leads the peak. |
| Fig. 3 caption and drawing note | Updated after the drawings session (mesh to scale, flattening schematic; resistive strips still 550/800 µm). |

## Waits for an answer (do not change before)

- Resistive-strip width and pitch. The text says 100 µm on 488 µm "to be confirmed". The drawings
  (`chamber_stack`, `readout_layout_*`, `readout_stack_3d`) draw 550 µm on 800 µm. Stephan decides.
- ~~What fills the 1.70 mm slot of the CAD under the board.~~ Settled by Dylan 2026-12-17: nothing; only the 5 mm
  Rohacell, glued directly under the board. The bow paragraph of v5 was updated to the bonded-Rohacell rows (12-17).
- The overpressure and the mounting of the board (bow paragraph range).
- The steel grade of the mesh (the paper says AISI 316, from Stephan).
- Pillar diameter and pitch, window, cathode copper, field cage: older notes in the draft, not affected by 12-14.
- Whether the 28 µm prepreg over the pads is the thickness after pressing (Stephan or Bertrand).
- Plating thickness of the pad via barrels (Bertrand). The table assumes 20 µm. The pad vias are NOT filled (Dylan,
  2026-12-17), so the open-barrel row stands.
- Composition or density of EM-370 and EM-528 (Bertrand). Decides 19.4 or 16.9 cm (±0.03 % X0 behind the gas).
- Dylan: keep or drop the Geant4 sentences on returning tracks; add a Geant4 entry to `refs.bib` if kept.

## Would have to be rerun

Nothing in Paper I. If Dylan switches the glass-epoxy X0 to 16.9 cm, change `mc.MAT['fr4']` in
`figs/make_material_stack.py`, rerun it, copy the figure (`make_figures.py paper1_v2 --only material_stack`) and the
tabular into `sections/material_table.tex` of v2–v5.

## Not needed for Paper I

- The response kernels, the sheet resistance and the capacitance of the resistive layer are not quoted in Paper I.
- The Geant4 comparison of the boards is not quoted in Paper I.
