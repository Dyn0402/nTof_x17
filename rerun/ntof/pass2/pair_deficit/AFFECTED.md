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
