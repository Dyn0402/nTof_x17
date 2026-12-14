# Gain after the flash, from the charge of tracks: findings

Date: 2026-12-03. Code is in this directory (`a1_main.py` is the main analysis). Tables are in `results/`. Figures
are in `$WORK_DATA/nTof_x17/gamma_flash/out/gain_recovery/`. Intermediates are in
`$WORK_DATA/nTof_x17/gamma_flash/sag/` (about 7 GB, can be deleted).

## The question

The flash puts about 100 pC/cm² of avalanche charge on the resistive anode in about 1 µs. The anode drains slowly
(board estimate: about 17 ms). While the charge sits on the anode, it lowers the local amplification voltage by
ΔV = σ/c′, with c′ ≈ 50 pF/cm². The gain e-folds every 22 V. The prediction is therefore a gain that is lower by
about 9 % on average right after a dedicated pulse, and that recovers over tens of ms. A parasitic pulse has half
the protons, so its deficit should be half as large. We test this with the charge of reconstructed tracks in the
n_TOF pass-1 tables (`stage3_vt`), as a function of the time since the flash.

## Method

- **Pulse intensity per track.** The intensity is in the `bunches` tree of the slim n_TOF files on EOS.
  `xrd_file.py` reads about 1 MB per file through XRootD. All 293 sub-runs were read, and 99.4 % of the 46.7 M
  tracks get an intensity. The intensities are bimodal: parasitic 300–500 ×10¹⁰ protons, dedicated 700–1000 ×10¹⁰.
- **The raw trend of the charge is not a gain trend.** Below about 8 ms in chambers A and C (about 25 ms in D),
  70–85 % of the tracks are a low-charge population (median charge 0.15–0.17 of the late-time value). These tracks
  have about twice the strips of genuine tracks (50–64 against 28) and a very small |tan y| (0.03–0.05 against
  0.19). We read them as an artefact of the readout recovering after the flash, not as tracks at low gain. Their
  disappearance depends on the pulse type: the median charge crosses half its late value 3.7 ms after a parasitic
  pulse and 8.5–9.8 ms after a dedicated pulse.
- **Estimator.** The gain at a given time is a maximum-likelihood scale of the charge distribution of the genuine
  tracks (charge above 0.7 of the reference) against the late-time (40–76 ms) distribution. The truncation is part
  of the model. Errors are a bootstrap over sub-runs.
- **Observable.** R(t) is the gain after dedicated pulses divided by the gain after parasitic pulses, at the same
  time since the flash. The track population at a given time is the same for both pulse types (above about 12 ms),
  so R isolates what depends on the size of the flash.
- Chamber B has no `q_per_len` and is not used.

## Result

| time since flash | R, chamber A | R, chamber C |
|---|---|---|
| 11.6 ms | 0.946 ± 0.006 | 0.973 ± 0.006 |
| 27.7 ms | 0.972 ± 0.004 | 0.967 ± 0.005 |
| 65.8 ms | 0.982 ± 0.004 | 0.985 ± 0.004 |

The gain is 3–5 % lower after a dedicated pulse than after a parasitic pulse at 8–20 ms. The size agrees with the
prediction (R ≈ 0.975 at 10 ms for a 17 ms drain). The time dependence does not agree: R has not returned to 1 at
66 ms. Chamber D gives R ≈ 0.98 at 28–66 ms and nothing earlier.

Fits of the difference between the two pulse types (`results/sag_fit.json`, `results/fixed_tau_fit.csv`):

- With the drain time fixed at 17 ms and a free constant offset (≈ 0.98), the dedicated-minus-parasitic deficit at
  t → 0 is 4.6 ± 0.9 % (A) and 2.7 ± 1.2 % (C). The prediction is 4.5 %.
- A drain time of 17 ms with no offset is rejected (χ² 55/7 in A, 53/7 in C).
- A drain time of 58 ± 17 ms (A) or 82 ± 48 ms (C) with no offset fits equally well.

The recovery time is therefore not determined. A deficit of about 9 % (A) and 5 % (C) at 1 ms after a dedicated
pulse is an extrapolation under the model, not a measurement.

Checks:

- The charge cut, the angle range, single-track events and the run period do not change R beyond the errors
  (`results/systematics_R.csv`).
- The late gain (40–76 ms) depends on the type of the current pulse (parasitic 1.00–1.01, dedicated 0.99) and not
  on the type of the previous pulse (differences ≤ 0.007). There is no carry-over from one pulse to the next.
- A test of the dependence on the cut argues against an additive baseline shift. The baseline was not measured
  directly.
- Through-going muons seen in A and C (11,852 pairs in beam runs) cannot confirm or reject a 2–5 % effect: the
  ratio is 0.92–1.07 with errors of 4–5 % in every window.
- In chamber A at y > 70 mm, R is 0.77–0.85 at 6.5–11.6 ms and recovers by 15–20 ms. The other bands in y are
  0.95–0.99. That band also keeps the low-charge population longest, so this is a lead and not a result.

## What this does not establish

- The gain deficit at 1 ms and the recovery time constant.
- That the difference between the pulse types is gain. Another change of the track population with pulse
  intensity could produce it.
- The absolute deficit. Only the ratio between the two pulse types is measured.
- The origin of the 2 % offset that remains at 76 ms.
- Chamber D before 25 ms, and chamber B at all.
- The nature of the low-charge population below 8 ms.
- Why through-going muons under beam have 20–25 % less charge at 40–76 ms than in beam-off runs, for both pulse
  types. This level shift does not behave like the sag, and its cause was not found.

## Production insulator (2026-12-14)

The prediction above used c′ = 0.50 µF/m² (50 pF/cm²), which comes from the shipped insulator (70.5 µm of Kapton-equivalent).
The production insulator (53.0 µm, bracket 44 to 58 µm) gives c′ = 0.644 µF/m², which is 1.29 times larger (1.19 to 1.53).
The voltage that a charge density puts on the sheet is σ/c′, so the predicted deficit is smaller by the same factor.

| | shipped | production, central | bracket |
|---|---|---|---|
| prediction, dedicated minus parasitic, t = 0 | 4.5 % | 3.5 % | 2.9 to 3.8 % |
| gain lower after a dedicated pulse, average | about 9 % | 7.0 % | 5.9 to 7.6 % |
| measured minus prediction, A (4.6 ± 0.9 %) | +0.1 σ | +1.2 σ | +0.9 to +1.8 σ |
| measured minus prediction, C (2.7 ± 1.2 %) | −1.5 σ | −0.7 σ | −0.9 to −0.2 σ |

The conclusion "the size agrees with the prediction" stays. The data cannot tell the two insulators apart. The drain time
of 17 ms depends on D = 1/(ρ_s c′), which the charge spread on the waveforms fixes, so it does not change. The fitted
recovery of 58 ± 17 ms would need ρ_s = 5.2 MΩ/sq with the production c′ (6.8 before), against a band of 1.10 to 1.98. The
deficit at 1 ms (9 % in A, 5 % in C) is the measured amplitude doubled, so it does not involve c′. The numbers come from
`ntof_processing/mm_flash/production_insulator.py`.
