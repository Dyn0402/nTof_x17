# MX17 pillars: what they cost and what we can afford (2026-12-20)

Report: `report.html` (built by `make_report.py`). Tables: `results/*.json`, copied from `/media/ucla/work/pillars`.

**Result.** The pillars sit on a **triangular lattice, 4.49 mm spacing** (all five chambers, bench and SPS), not on the
square 4.68 mm grid of `3498A_bulk.gbr`. Effective (charge-absorbing) diameter 1.25 / 1.43 / 1.51 / 1.27 / 1.04 mm for
A to E (E in the SPS beam: 0.96), so 4 to 10 % of the area is shadowed. Efficiency cost: −0.3 ± 0.5 points on the bench,
−1.3 ± 0.2 at the SPS (low gain, head-on). More pillars are better than larger ones: about 1 mm as made at 3 mm spacing
is a reasonable limit (10 % shadowed). No data show that this makes a chamber more stable; that part is an argument.

Dylan accepted on 2026-12-20 that the Gerber is the wrong mask: ledger §0c, `papers/PUBLICATION_BLOCK.md`.

Any test made on the square 4.68 mm grid finds nothing and says nothing about the pillars (`search.py`, `shadow.py`,
`sps_joint.py` as first written, and the October search in MX17_Geant).

| step | script |
|---|---|
| inputs: SPS tracks, pass-1 bench tables | `sps_fold.py` (run 63), `bench.py`, `search.py:data`, `sps_joint.py:get` |
| blind power spectrum (found the lattice) | `spectrum.py CH` |
| lattice fit: spacing, rotation, shift | `hexfit.py CH` → `hex_CH.json` |
| effective diameter, radial profile | `deadradius.py CH`, `sps_radius.py`; splits and detuned lattices `radius_split.py CH`; 4×4 map `bmap.py CH` |
| efficiency, angle, charge reserve | `eff_bench.py CH`, `cost.py CH`, `sps_eff.py` (the efficiency of `cost.py` is superseded by `eff_bench.py`: full denominator) |
| closure of the diameter | `calib.py det3 1` |
| simulation (on `rerun/model_audit/ws_floor/floor_toy.py`) | `toy.py det3 1. 840 bench` (8 min, 14 cores) + `toy_ana.py bench`, `charge_scan.py bench 1. 3000`, `charge_scan.py co2cf4 .45 3000`, `valid.py A det3 8` |
| drift-field lines at a pillar cap | `field.py` |
| figures, report | `folded.py`, `grid_fig.py` (mask file against data), `figs_data.py`, `figs_toy.py`, `make_report.py` |

CH is A to E, `SPS` (own position) or `SPStel` (telescope position). Chamber E at the SPS is the same board as on the bench.
