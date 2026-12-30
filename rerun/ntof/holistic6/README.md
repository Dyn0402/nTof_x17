# n_TOF X17 follow-up, round 6 (2026-12-30)

**Absolute capsule numbers (beam place, captures, ³He share, ¹²B yield, limits) are replaced by `../holistic7` (2026-12-30).**

Start with `report.html` (made by `make_report.py`). It follows `../holistic5`.

| Subject | Now |
|---|---|
| Neighbouring pairs, vertex < 20 mm | 35 seen, 41.6 ± 2.5 ± 4.2 expected (round 5: ~55). No lack |
| Neighbouring pairs, 60–150 mm | 117 seen, 81.5 expected; only with D as second arm. About 2σ, cause unknown |
| Capsule capture tracks, 3–16 ms | 1.3 ± 0.3 × Geant4 with the corrected beam (1.50 before). Not established |
| Beam on the capsule | profile file is in the FLUKA axes (hall turned by 141.84°) and at 19.3 m, not 19.65 m. **To be confirmed by n_TOF** |
| Early hard pulses | unchanged, 1.6–2.2 (³He about 2.4 since round 8, scaled), cause unknown |

Roles: `neigh` (referee `ref6a`), `earlytrk` (referee `ref6b`, who found the axes). `tools/fix_pipe.py` corrects the room tables; `tools/x.sh` and `cmp.py` tested `--crossing`.

## Traps
- **Never correct only the axes or only the height of the beam.** They partly cancel: 1.15 or 2.4 instead of 1.3.
- Fast (¹²B) and slow (capture) beam centres are 3.9 mm apart at 19.65 m. Quote them separately; "(10.9, 7.0) mm" is not a place of the slow beam.
- `sept26_prelim_analysis/capsule_b12_fit.py`, `ear2_beam` tables and the gun of MX17_Full_Geant still have the old axes. All absolute capsule numbers (captures, ³He absorption, X17 yield, ¹²B yield 0.91 → ~1.28 ± 0.35) are on them.
- Do not multiply by 1.16 "for the hall": that was a difference in capsule position between two samples.
