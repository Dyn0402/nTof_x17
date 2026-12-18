# Sheet resistance of the resistive strips: one proposed value (2026-12-16)

**2026-12-18 (Dylan):** the papers quote, per chamber, the mean of the three readings below (pass 1, joint, shape), with
their spread (at least 12 %) and 5 % on K as the uncertainty: A 4.0 ± 1.0, B 2.9 ± 0.4, C 2.8 ± 1.0, D 2.3 ± 0.3, E 5.6 ± 0.7
(`../board_matching_2026-12-17/paper_numbers.py`). Paper I quotes chamber A; the technical report gives all three readings
and how each one handles the drift diffusion.

**Status (2026-12-17, against `../DECISIONS_LEDGER_2026-12-17.md`): no single paste value is decided.** This analysis proposes
3.7 ± 0.5 MΩ/□ for the paste (3.8 ± 0.5 before the K update of 12-17 below), and the chamber's own value where a chamber is named. That is
a proposal from an analysis session. Dylan has not chosen the value the papers quote. Stephan's own statement,
relayed by Dylan on 2026-12-16, is about 3 MΩ/□, ± 40–50 %. The three numbers below (4.0 ± 0.7 from the probe,
3.5 ± 0.7 from the charge spread, and the combined 3.7 ± 0.5) are our derivations. `report.html` has the figure.

**K updated 2026-12-17** (`k_486.py`, `k_486.txt`): the conversion constant K of ρ = K/D was 14.2 × 10⁻⁴ mm²/ns at
1 MΩ/□, from response kernels with the 550/800 µm strips. With the strips as built (486 on 780 µm, gaps over the pad
centres) the same solver (W1, nx 3120, production insulator, deposit on a strip) gives **13.9 × 10⁻⁴** (D_fit/D_sheet
0.893). Every ρ from the charge spread drops by 2.3 %: chamber values A 3.7, B 2.7, C 3.0, D 2.0, E 6.3 (beam) and
5.4 (bench); mean of five 3.5 ± 0.7 over all methods (3.6 with the pass-1 column alone), A–D 2.9 or 3.0; combined with the
probe 3.7 ± 0.5. The `strip_capacitance.py` estimate (+6 % c′, not applied) is superseded by this solve.

The notebook readings are direct multimeter readings in MΩ, not MΩ/□ (Stephan, relayed by Dylan at 15:39 on
2026-12-16). The 4.0 ± 0.7 MΩ/□ comes from converting them with the probe geometry. Dylan also asked whether the
uncertainty on each reading should be larger than 10 %.

| | MΩ/□ | source |
|---|---|---|
| probe on the sanded boards | 4.0 ± 0.7 | `../stephan_bulklab_notes_2026-12-08/` |
| charge spread, mean of five chambers | 3.5 ± 0.7 (3.6 with K = 14.2) | `synthesis.py` |
| gain recovery after the γ flash, A (full recovery assumed) | 5.3 (4.0 to 7.3) | `flash_tau_free.py` |
| the same, C | 7.5 (5.0 to 13.4) | same, weak |

By chamber (mean and spread of three readings of the same charge spread): A 4.0 ± 1.0, B 2.9 ± 0.4, C 2.9 ± 1.0, D 2.3 ± 0.2, E 5.7 ± 0.7.

## What was closed
- **Probe against charge spread** (was 4.0 against 2.9). The 2.9 left out chamber E. With E the mean is 3.6, and the difference is 0.4 ± 1.0.
- **Chamber E, beam against bench** (was 2.2 against 3.0 to 5.5 × 10⁻⁴ mm²/ns). The bench range came from fits of Y alone that assumed the drift diffusion. The joint
  X and Y fit measures it and gives 2.57, flat from 2.2 to 3.0 (`sps_beam_test_26/analysis/cloud_basics/FINDINGS.md` §28, 12 October). The beam spot is not a special place on the board (1.1 × the board mean).
- **Conversion** (`strip_capacitance.py`). Real strips over real pads have 6 % more capacitance than the sheet formula. This would lower ρ by 6 %. It is not applied.

## What stays open
- **The chambers differ by a factor 2.5** (D to E). The probe found 2.8 to 5.2 between boards, and a factor 2.2 between single points of PCB 4. Inside one chamber D varies by about 10 to 13 % rms (`d_map.py`, chamber A). Board to chamber: adopted 2026-12-18 from the resistances and the dates (A = PCB 2, B = PCB 4, C = PCB 3, D = PCB 6, E = PCB 1; `../board_matching_2026-12-17/`). With it each chamber is 0.77 times its board, within 16 %.
- **The three readings of the charge spread are not independent.** They share the conversion and most of the data. On C they differ by a factor 2.
- **The probe's conversion assumes that all 51 strips under the bars are in contact.** If some are not, the probe value is too high. With 46 in contact the two means are equal.
  Point-like contacts would also add a resistance proportional to ρ, which would lower the result to 1.4 to 1.9. The charge spread disfavors this.
- **The flash value assumes that the gain recovers fully.** With a free offset neither chamber constrains the resistance (A 0.7 to 6.0).

A 3.7 MΩ/□ strip drains in 41 ms. The γ-flash accounting still uses 17 ms (n_TOF work, not touched here).
