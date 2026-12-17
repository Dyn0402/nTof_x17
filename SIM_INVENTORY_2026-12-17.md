# Paper I: every simulated number, and which detector it was made with (2026-12-17)

This file lists every number, table and figure of Paper I (`papers/paper1_v5/`) and of the technical report
(`papers/paper1_techreport/`) that comes from a simulation or from a calculation on the detector description. For each
one it gives the producer, the chamber the producer used, and whether the description of 2026-12-17
(`docs/detector_spec/DECISIONS_LEDGER_2026-12-17.md`, Geant4 header MX17_Geant `dcb8e88`) changes it. Six items were
stale and were redone on 2026-12-17. The old and new values are in the last column.

Paths: `figs/` is `papers/paper1_v2/figs/`; `MX17_Geant` is `~/CLionProjects/MX17_Geant`.

## The Geant4 header change of the day

Dylan decided on 2026-12-17 that the pad vias are not filled. The header did not place them. MX17_Geant `dcb8e88` now
builds the 262 144 plated vias (Gerber `DFS3498A_pla2-5`, L4 → L7, Ø 0.25 mm, 20 µm wall assumed, plus 1712 + 64 vias
outside the active area). The copper barrels sit in the three 100 µm glass-epoxy layers, and the empty bore (Ø 0.21 mm) is
removed from the pads, the strip lands, the L7 lands and the glass-epoxy. The barrels add 7.1 µm of copper and the bores
remove 5.4 µm of copper and 17 µm of glass-epoxy. The net change of x/X0 is therefore about zero (−0.002 %). The window
gap is already filled with the chamber gas, as the decision "flushed" requires. Checks: geometry dump diff (only the
intended volumes), overlap test (14 879 checks), 200-event smoke run, same-seed comparison. Details:
`MX17_Geant/HANDOFF.md`, row `dcb8e88` in `docs/detector_spec/CHANGES_2026-12-14.md`.

The Paper I material table had added the barrels alone (+0.055 % X0) and removed no bore. That is the first item below.

## Inventory

| # | item (paper location) | producer | detector it used | stale? | action | old → new |
|---|---|---|---|---|---|---|
| 1 | material in front of the drift gas and the whole chamber, pies (v5 §2.3 `fig:pies`; v5 L196) | `figs/make_material_pies.py` (layers of `make_material_stack.py`) | ledger values of 12-16, open vias counted as barrels only | **yes** (vias) | bores taken off the pads, lands and glass-epoxy; barrel in the dielectrics only | whole chamber 0.91 → **0.86 %** X0; board share 70 → 69 % ("about 70 %" kept); front 0.11 % and 0.17 % with air unchanged |
| 2 | stack figure and table (TR T2c `fig:stack`, `tab:material`, L25–26) | `figs/make_material_stack.py` | as #1 | **yes** | as #1; table and caption regenerated | behind the drift gas 0.78 → **0.73 %**; whole 0.91 → 0.86 %; via row 0.055 → 0.050 % with the bores −0.050 % (net ~0; −0.015/+0.014 % for 15/25 µm plating) |
| 3 | Geant4 returning-track fraction, e± 2–18 MeV (v5 L199; TR T2c L23–25) | `MX17_Geant/reports/board_2026-12-14/run_point.py` | header `1eaefe9`: 550/800 strips, Al on the drift side, 25 µm back foil, plain field cage, no vias; the thick-board test at `e932346` with the old mesh | **yes** | same 42 points, seeds and 1.26 × 10⁶ events on `dcb8e88`, production and CAD 1.70 mm board (`reports/header_dcb8e88_2026-12-17/`) | 0.556 → **0.530 %** ("0.6 %" → "0.5 %"); thick board 0.47/0.46 → **0.549/0.530 %** ("hardly changes") |
| 4 | board bow plausibility (v5 A2 `Plausibility`) | `MX17_Geant/mechanics/pcb_bow/production_scan.py` | 25 µm back foil | **yes** | `T_MY` = 60 µm, all 74 scenarios rerun; 25 µm scan kept | nominal (Rohacell + foil bonded) 0.68 → **0.47 mm** at 3 mbar, 1.00 → **0.75** at 5 mbar; range 0.5–0.9 → **0.3–0.9 mm**; 1.2 mm at 5–13 → **5–17 mbar**, nominal 6.6 → **9 mbar**; weight 0.03 → 0.02 mm; mesh tension 0.05 → 0.04 mm. Shape test Σχ² loose 811, bonded 1328 (786, 1265 before) |
| 5 | sheet-resistance constant K and `tab:rhosfit` (TR T2 app:rhos) | `docs/detector_spec/sheet_resistance_2026-12-16/synthesis.py`, K from the response solver | kernels with 550/800 µm strips | **yes** | W1 kernels at nx 3120, production insulator, 486/780 strips, deposit on a strip (`k_486.py`) | K 1.42 → **1.39 × 10⁻³** mm²/ns; A 3.7, B 2.8 → **2.7**, C 3.1 → **3.0**, D 2.1 → **2.0**, E beam 6.5 → **6.3**, E bench 5.5 → **5.4** MΩ/□; means 3.6 (five) and 2.9 (A–D) unchanged; README's proposal 3.8 → 3.7 ± 0.5 |
| 6 | strip capacitance and direct coupling (TR T2b app:capacitance; T6 askDylan and "×10 too weak") | `docs/detector_spec/stackup_3498A/capacitance/cap_stack.py`, `pulse_coupling.py` | 550 µm strips centred on the pad columns | **yes** (width and registration) | `--esl-w 486`, the four resistive-strip cases; the as-built case is "over the column border" | 134–147 → **138–142 pF**; neighbour 10–11.5 → **16–17 pF**; direct pulse 2–2.5 → **~3 %** (1.1–6.9 % over the DREAM bracket); T6 "×10" → **"×4"** |
| 7 | X asymmetry, full simulation (TR T6 sec:xasym) | `MX17_Geant/scratchpad/2026-12-16/strip780/` | 486/780, production insulator, 4 MΩ/□ (current) | text stale | the sentence "we have not reproduced the size" replaced by the result (proposal of `rerun/paper1_gap/xasym_registration/README.md`) | "not reproduced" → B reproduced (factor 1.04 ± 0.19), E about half (2.3 ± 0.4), A has an unexplained constant |
| 8 | pointing and scattering in front of the chamber (v5 §1 `fig:pointing`, §10 L12–25) | `figs/make_pointing.py`, `figs/mcs_common.py` | 60 µm Mylar without its 0.2 µm Al, 95/5 gas gap | no | none (the Al is 2 × 10⁻⁴ % X0) | — |
| 9 | ~40 squares, ~100 MΩ to the HV contact (v5 §2) | analytic, 486 µm | current | no | none | — |
| 10 | 33 kV/cm at 490 V (v5 fig:chamber) | analytic | — | no | none | — |
| 11 | ideal-event angle floor 0.3–0.5° (v5 §4) | `rerun/model_audit/ws_floor/floor_toy.py` | bench gas, pass-1 bundles; no board or Geant4 | no | none | — |
| 12 | telescope + muon scattering ≈ 0.05° (v5 §4) | `rerun/model_audit/followups/gb_m3_angle/ms_mc.py` | chamber scanned 0–16 % X0 | no | none | — |
| 13 | drift velocity, water, drying (v5 §5 `fig:vE`, `fig:drying`) | `figs/make_gas_vE_all.py`, `rerun/paper1_gas/` (Magboltz) | 95/5 + water + air, 745.8 Torr | no | none | — |
| 14 | O₂ and water at SPS (v5 §5 `fig:attach_charge`, A3 `fig:attach`) | `rerun/paper1_spsfigs/`, Magboltz grids | 88/10/2 and 93/5/2, 720.8 Torr | no | none | — |
| 15 | forward model next to an event (v5 §3 `muon_data_model`) | `figs/make_displays_v2.py` | data-calibrated kernel, no board input | no | none | — |
| 16 | scattering in the drift gas (v5 §10 `fig:gasscatter`) | `figs/make_gas_scatter.py`, now `figs/make_gas_scatter_g4.py` | 28.2 mm of Ar/iC₄H₁₀ **95/5 at 1 atm**; Geant4 at 30 mm since 12-17 | decided | **Dylan 12-17: all of Paper I uses 95/5** | 90/10 at ~0.95 atm would lower x/X0 by ~7 % and the angles by ~3 % (≤ 0.07° at 3 MeV) |
| 17 | pillars cover 1.3 % (TR T2) | analytic, Ø 0.6 mm | current | no | none | — |
| 18 | probe conversion of the notebook readings (TR `tab:rhos`) | `rhos_compare.py`, f = 486/780 | current | no | none | — |
| 19 | 205–280 pF from the pedestals, 60–140 pF off the board (TR T2b) | `ntof_pedestal_qa` + DREAM noise model | subtracts #6 | no (60–140 still holds with 138–142) | none | — |
| 20 | record-end duration within 5 ns (TR T4) | `rerun/paper1_gap/window_bias/` | no geometry | no | none | — |
| 21 | Magboltz d ln v/d ln T, β (TR T5) | `rerun/paper1_gap/gapmap.py` | bench gas grid | no | none | — |
| 22 | field-cage potentials and fringe length (v5 §9, TR T7) | analytic, rings from the CAD | current | no | none | — |

Not in Paper I (checked): γ-flash charge, Garfield field maps and mesh transparency, simulated efficiency or acceptance,
the response kernels themselves (they enter only through K, item 5).

## Pushed to Overleaf (2026-12-17)

- `paper1_v5`: `sections/02_chambers.tex`, `sections/A2_bow.tex`, `sections/A0_material.tex` and
  `sections/material_table.tex` (both not input, kept consistent), `figures/material_pies.pdf`,
  `figures/material_stack.pdf`.
- `paper1_techreport`: `sections/T2_design_production.tex`, `sections/T2b_readout.tex`, `sections/T2c_material.tex`,
  `sections/T6_parked.tex`, `sections/material_table.tex`, `figures/material_stack.pdf`.

## For Dylan

1. **Decided (Dylan, 12-17): all of Paper I uses 95/5.** Was: gas of the drift-gas scattering figure (item 16). Section 10 is about the leptons of n_TOF, which ran in 90/10 at
   about 0.95 atm, but the figure uses the bench gas, 95/5 at 1 atm. The change is about 3 % in angle. Which gas and
   pressure should that figure represent?
2. **The bow (item 4).** With the 60 µm foil the bonded nominal mounting explains less of the measured depth (0.47 mm at
   3 mbar against 1.2–2.3 mm). The text says so. The shape test still prefers the loose Rohacell.
3. **The local build reads the old drawing of Fig. 3(a).** Both `main.tex` files have
   `\graphicspath{{../paper1_v2/figures/}{figures/}}`, and `paper1_v2/figures/chamber_stack_a.pdf` is the copy of 12-14
   (cathode 58 µm, back foil 25 µm). Overleaf uses `figures/` and is correct. This is a drawing, not a simulation, and was
   not changed here.
4. **The sheet-resistance proposal** in `sheet_resistance_2026-12-16/README.md` moves from 3.8 to 3.7 ± 0.5 MΩ/□. The
   ledger (§2, §9.6) still quotes 3.8 as the analysis proposal. No value is decided for the papers.
