# ntof_calorimetry — scintillator energy scale, liquid salvage, MM dE/dx

The plan, and the results so far, are in `PLAN.md`. Outputs go to
`/media/dylan/data/x17/calorimetry/` (`paths.spell('calo')`, override with
`X17_CALO_OUT`); the report is `report.html` there.

## Detector description changed on 2026-12-14: what this folder still carries

- The wall and plastic comparison (`wall_plastic.py`, `G4_PARTS` = `wp_g4/parts`) and the Geant4 events of `mm_edep_combo.py` (`wp_g4/parts` joined with the `g4_angle` reduction) come from `full_sim/neutrons_thermal_trig_2cm_nose` of 2026-07-23. That sample has the legacy module (554 µm board, 30 µm solid steel mesh). The C3 pair sample (`pair_sensitivity.py`, `pairs_thermal_trig_2cm_nose`, finished 2026-07-24) is also legacy. The muon anchors `wp_g4/muons` (condor 4454427, October) and the C2 singles (`g4_response.py`, `condor/submit_c2.py`, 8 October) have the 1.70 mm CAD board and the placeholder mesh. The date of the muons is inferred from the cluster number and file dates (14 October), not from a sidecar.
- The production board is 0.50 mm in the active area and the mesh is Asada MS-400/19 (0.0071 g/cm²). Both are described in the ledger.
- Estimates only (`MX17_Geant/reports/board_2026-12-14/REPORT.md`). For the C2 singles, the chance that a 1.5 MeV electron reaches the plastic goes from 0.001 to 0.09, and from 0.13 to 0.33 at 2 MeV. The missing-energy floor falls by about 0.36 MeV, and the kNN energy estimators trained on the singles (T below 3.5 MeV) shift by the same amount, against their 0.45 to 0.8 MeV width.
- For `wall_plastic.py` the new board raises the simulated plastic energy by about 0.15 MeV and lowers the wall deposit by 3 to 7 %. The quoted data/Geant4 ratios would move toward 1 (plastic A1 1.05 to about 1.02, C1 1.15 to about 1.12, wall A 0.95 to about 0.98 to 1.01). The C1 excess is not explained by the board.
- The scattering behind the board is 0.67 to 0.72 times the old value. The track-passport result that the wall follows the gap angle with exponent 0.5 in data and 0.1 in Geant4 therefore needs to be redone. The report cannot size the new exponent.
- Still to do: regenerate the Geant4 samples with the current `mm_sim` and `MX17_Full_Geant` (`condor/submit_c2.py`, `condor/submit_c3_reduce.py`), then rerun `g4_response`, `mm_edep_combo`, `wall_plastic` and `track_passport` in that order. Nothing was rerun on 2026-12-14.
- Not affected: the Heed/`g4_digi` simulations of `mm_edep_sim.py` (gas only) and every number measured on data (MIP scales, `c1`, `c4`).
- Ledger: `docs/detector_spec/CHANGES_2026-12-14.md`.

```bash
PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.mip_sample beam     # ~1 min
PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.mip_sample cosmic   # ~40 min, reads n_TOF trees
PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.scint_ecal          # C1, ~5 min
PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.liquid_salvage      # C4
PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.make_report
PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.wall_plastic        # wall + plastic vs beam e- and Geant4 (needs stack_edep.py output)
PYTHONPATH=. .venv/bin/python -m ntof_calorimetry.make_wp_deck        # notes/scint-calorimetry
```

**Gotchas**
- The plastic keVee scale of `srccal_energy_calib.json` under-reads by 3-24 % at
  the MIP. For energies above ~2 MeV use `c1/calib_plastic_e.json` (MIP-anchored).
- The liquid keVee scale of the same file is wrong by ×5-7: it was never a
  Compton-edge calibration. Use the MIP scale in `c4/mip_scale.csv`.
- In-beam through-goers are not a MIP sample: most do not penetrate the stack.

**MM energy deposit per track (2026-10-14):** `heed_edep` → `mm_edep_sim` / `mm_edep_data` → `mm_edep_ana` → `mm_edep_combo`. Results and status: `MM_EDEP.md`.

**Track passport (2026-10-15):** after `mm_edep_ana`, run `python -m ntof_calorimetry.track_passport` (~10 min) and
then `python -m ntof_calorimetry.make_passport_report` and `python -m ntof_calorimetry.make_passport_deck` (slide note `track-passport`; delete `passport/deck_cache_beamcal.pkl` after an analysis rerun). This combines every layer per track, and also holds the
beam-sim MM calibration. Output: `<calo>/passport/report.html`. Summary in `MM_EDEP.md`.
The pickles in `<calo>` were written with numpy 2. A numpy-1.26 venv cannot read them; re-save them through
parquet in a numpy-2 env.
