# n_TOF X17 follow-up, round 11 (from 2027-01-02)

Follows `../holistic10`. Rules for the roles: `BRIEF.md`. Each role has `roles/<role>/FINDINGS.txt`; full work folders: `$WORK_DATA/ntof_pass2/holistic11/<role>/`. Only `b12ctr11` is refereed.

| Role | Question | Answer |
|---|---|---|
| `b12ctr11`, refereed by `refb12ctr11` (use the referee's values) | Why do the counters hold ten times more ¹²B-like decays than simulated? | **The comparison of round 10 left out the fast neutrons outside the beam.** With them the simulation gives about 75 % of the need, which agrees within 30–40 %. Rate without own-wall pulse, no target / ³He: 0.9 (+0.5 −0.2), simulated about 0.6. ¹²B to subtract from the early hard pulses: 23 (+8 −5) / 30 ± 5 (none / B₄C), so data / Geant4 becomes **1.76 / 2.02 / 2.60–2.62** |
| `data11` | Hard plastic pulses (3–7 MeV) before 1 ms, data | Measured for all three targets. Per 7e12 protons at 0.178–1 ms: 94 ± 4 / 211 ± 18 / 534 ± 48. Energy scale with B₄C and ³He is the weak point (11–14 % without the correction). No resonance of Cl, Mn, Cu, W, Ag, Co or Bi from the set-up, which does not exclude chlorine |
| `sim11` | The same, Geant4 | Running |
| `width11` | Cause of the 4.5 mm of extra pointing width | **Not a beam 10 % wider** (about a fifth of the variance), not a displaced beam alone, not the capsule place. Angle errors of about 20 mrad or 16 % more scattering are both allowed. Stated limit |
| `occ11` | Could X17 be measured at early times with a DAQ that records everything? (hypothetical) | **No, for two separate reasons.** About 0.02 accepted X17 pairs in the whole campaign at the ATOMKI strength, and 160–280 tracks per chamber and drift window at 1–2.6 µs |
