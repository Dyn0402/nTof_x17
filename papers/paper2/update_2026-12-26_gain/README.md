# Charge sharing against the gain, with the present chain (2026-12-26)

Dylan chose "repeat the check with the present chain, then include it" on the decision page. This replaces the August hits-based check
(`sps_beam_test_26/analysis/EXTRACTION_2026-08-05b.md` §9).

**Data.** SPS run 66, chamber E, normal incidence, Ar/CF4/iC4H10 88/10/2, drift 700.5 V, resistive strips 780 to 580 V in nine steps, zero
suppression at 4 sigma. Waveforms from `decoded_root_fa80c06`, events and bad channels from `rerun/model_audit/sps_build_cache.py`.

**Result** (`summary.json`; amplitude bins between 450 and 3200 ADC, `results.json`).

| | X | Y |
|---|---|---|
| relative signal at 580 V (780 V = 1) | 0.51 | 0.50 |
| first neighbour / leading strip, 780 V | 0.374 ± 0.001 | 0.379 ± 0.001 |
| the same, 580 V | 0.385 ± 0.002 | 0.385 ± 0.002 |
| rise when the signal halves | 3.0 ± 0.5 % | 1.7 ± 0.8 % |

The errors of the last row are scaled by the scatter of the points (chi2 11.4 and 26.5 for 7).

**What it does not say.** The signal changes by a factor of 2 only, although the voltage changes by 200 V. The supply current falls by a
factor of 1.8 over the same steps, which supports the small lever. The dependence is small and not zero, and we have not looked for its origin.
We do not claim that the sharing is independent of the gain.

**Model fits, no result.** `gain_model.py` fits sigma0 per voltage on 600 planes. X gives 0.32 ± 0.03 mm at 780 V, 0.35 ± 0.15 at 580 V, and no
usable value at 680 V. The chi2 is about 13 to 15 per degree of freedom and almost flat. The Y fits were stopped for this reason.

**Run:** `build_gain.py --runs <local copy of EOS p2_sps_july/runs> --out <cache>`, `gain_sharing.py --cache <cache>`, `summary.py`. Scratch:
`/media/ucla/work/paper2_update/gain/` (copy of EOS data and caches, can be deleted).
