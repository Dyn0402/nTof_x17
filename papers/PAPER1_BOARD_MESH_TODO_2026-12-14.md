# Paper I: what the board, insulator and mesh changes of 2026-12-14 touch

The ledger of the changes is `docs/detector_spec/CHANGES_2026-12-14.md`. This page is the audit of Paper I against
it (v2 is the version on Overleaf; v3, v4, v5 and the technical report carry copies of the same text). It lists what
is done, what is in work, and what waits for an answer.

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

## In work (sub-sessions started 2026-12-14, evening)

1. Drawings: the mesh in `chamber_stack` (19 µm wires on a 67 µm pitch, round) and in `readout_stack_3d` and its
   3D page (19/67 µm, two wires thick) is the old placeholder. Labels still say "kapton".
2. Text audit of v2 against the regenerated numbers, and the same edits in v3 to v5 and the technical report:
   - every number taken from `material_stack.json` (material subsection, pointing paragraph, introduction,
     conclusions, captions);
   - the via barrels (about 0.06 % X0 with 20 µm of plating) are not in the material table;
   - the glass-epoxy radiation length (19.4 cm in the table, 16.9 cm in the Geant4 material);
   - the sentence on the material behind the drift gas ("matters only through particles that scatter back"), which
     can now quote the Geant4 result;
   - the construction appendix sentence "Two disagreements with what we used so far remain", which is now resolved;
   - the "simulation of ideal events" (0.3 to 0.5°) in the tracking section: check which simulation it is and whether
     it uses the response kernels;
   - notes to Stephan and Dylan that the new information answers or makes stale.

## Waits for an answer (do not change before)

- Resistive-strip width and pitch. The text says 100 µm on 488 µm "to be confirmed". The drawings
  (`chamber_stack`, `readout_layout_*`, `readout_stack_3d`) draw 550 µm on 800 µm. Stephan decides.
- What fills the 1.70 mm slot of the CAD under the board. If something is glued there, the material table, the
  Geant4 board and the bow paragraph change again.
- The overpressure and the mounting of the board (bow paragraph range).
- The steel grade of the mesh (the paper says AISI 316, from Stephan).
- Pillar diameter and pitch, window, cathode copper, field cage: older notes in the draft, not affected by 12-14.

## Not needed for Paper I

- The response kernels, the sheet resistance and the capacitance of the resistive layer are not quoted in Paper I.
- The Geant4 comparison of the boards is not quoted in Paper I.
