# Does the measured capsule position change the predicted same-chamber pairs?

**2026-12-30:** made with the old beam axes and with the rear aluminium sheet of the walls. The capsule axis is now at x ≈ −15, z ≈ −10 mm (`../../holistic7`). The conclusion
(ratios, not absolute rates) is not expected to change; it was not rerun.

2026-12-25, `compare.py` → `results.csv`. Geant4 with the capsule at x −12.2, y −35, z −5.7 mm, axis slopes −0.082 / +0.097 (`--capsule-pose`, MX17_Full_Geant 459c06b),
against the drawn position. Jobs: MX17_Geant `scripts/condor/ntof_pose`, lxplus `~/condor/ntof/G4POSE1225`, cluster 4889816 (48 of 50 jobs used).

**No. The position does not explain the extra pairs in the data.**

- ¹²B: fraction of tracked events with a true second track, measured / drawn = 0.98 ± 0.02 (measured trigger edges), 1.00 ± 0.02 (0.5 MIP).
- Captures in the capsule's aluminium: 0.89 ± 0.2 (measured edges, only 19 pairs at the new position), 0.88 ± 0.10 (0.5 MIP). The data are 2.4 ± 0.6 times the prediction.
- The captures at the drawn position, enhanced ×20, agree with the library g3163d6b (1.03 ± 0.18 at 0.5 MIP), so the enhancement is unbiased within that error.
- Not tested here: the reconstruction of the moved samples (the two-track efficiency of the drawn samples is folded over the new separations), and trigger rates on an absolute scale.
