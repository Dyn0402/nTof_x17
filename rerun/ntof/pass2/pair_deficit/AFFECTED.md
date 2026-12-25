# Which analyses use late tracks as neutron captures?

Since 2026-12-24 we know that most tracks later than ~20 ms after the flash are electrons from ¹²B decay (`report.html`). Redone on 2026-12-25: the capsule position (`capsule_b12_fit.py`; the capsule is ~35 mm lower than drawn). The other items have not been redone. The list comes from reading the time cuts in the code, not from re-running the analyses.

| Analysis | Time range | Why it must be checked |
|---|---|---|
| `ntof_calorimetry/` electron comparison with Geant4 (plastic 1.02-1.15, wall 0.95-0.96) | >= 40 ms | the data are almost purely ¹²B, the Geant4 electrons are from captures; the energy spectra differ |
| `ntof_calorimetry/track_passport.py` | >= 12 ms | it converts the time to a neutron energy, which has no meaning for a ¹²B decay |
| `sept26_prelim_analysis/capsule_pose.py` (Geant4 template of Al captures) and `capsule_tof.py` (>= 12 ms) | all / >= 12 ms | ¹²B is made in the CFRP by fast neutrons, so the source has another shape and another beam profile than the Al captures. **Do this before the pose fits of step 8.** |
| `sept26_prelim_analysis/same_chamber_*.py`, `det_a_intra.py --tof-min-ms 12` | >= 12 / 25 ms | the pair comparison itself; the opening-angle comparison at >= 25 ms tests ¹²B delta rays, not captures |
| `ntof_scint_stack/` (`LATE_MS` = 10 ms) | > 10 ms | the efficiency maps only use the tracks as probes, so the effect should be small; the electron energy spectrum is different |
| `rerun/ntof/improve/`, `rerun/ntof/ringing/` (late samples, 25 ms) | >= 25 ms | the tracks are used as straight lines from the capsule; only the assumed source changes |
| every rate or background estimate that uses the thermal library with its Al gammas | all | Geant4 emits the 7.72 MeV gamma in 66 % of the captures; evaluated 21-27 % |

**Added 2026-12-26 (wide check, `rerun/ntof/holistic/`):**

| Analysis | Why it must be checked |
|---|---|
| everything that read `context`'s old slim export (`ntof_scint_stack/`, `det_a_scint.py`, `pair_timing.py`, `slim_export.py`, `ntof_athens_26/insitu_maps.py`) | about 9 % of the triggers were missing; the complete export is the default since `b7cd5814`, results not redone |
| `ntof_calorimetry/wall_plastic.py` outputs (`<calo>/wp`) | the bars of arm C were mirrored in the Geant4 comparison; the code is fixed, the outputs are old |
| anything that uses one common trigger edge, or B plastic at 50 mV/MeV | the edges differ per bar: `rerun/ntof/holistic/tables/edges_final.csv` |
| anything that selects with `coinc_A` | it misses 17 % of the good late A tracks |
| anything that uses D tracks before 26 ms | false tracks from channel ringing |
| late rates and "tracks per trigger" from stage 1 | 291,328 triggers without a hit are missing, 3.7-4.1 % after 30 ms |
| pair counts in one chamber | 8 % (C) to 20 % (A) of the late second "tracks" are X-ray points |
| pairs in two chambers with \|dt\| < 150 ns on the old track time | the cut accepts unrelated tracks over ~770 ns |
| early background from the Geant4 capture library | 3 to 10 times too low at 1-20 ms |
