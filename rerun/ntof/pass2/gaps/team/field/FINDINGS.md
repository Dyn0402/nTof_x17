# field: is chamber D's short drift gap an electrical effect? (2026-12-23)

**Answer: no electrical fault that we can construct explains it.** Confidence: high for the field cage and for a wrong uniform voltage, medium-high for a cathode that is not an equipotential.

## Established
1. **The supply was at the nominal voltage.** D's drift channel read 700.0 V in all 607 sub-runs of runs 79-162 (1 s samples, extremes 695.5-704.8 V). `hv_ntof.py`, `hv_ntof.parquet`.
2. **D's resistor chain is intact.** The n_TOF current monitor has an offset of -0.06 to -0.09 uA and steps of 0.02 uA, but it follows the voltage. The slope of the July drift scan (100-1200 V) gives 2.77 GOhm for D, 2.73 for A, 2.85 for C (bench: 3.02, 2.98, 2.72), and no current in B, which has no chain. At 700 V D reads 0.18 uA in every period, like A and C. One shorted resistor would read ~0.27 uA, an open chain 0. `docs/detector_spec/FIELD_CAGE.md` section 4 says this monitor cannot be used; it can, once the offset is fitted.
3. **A field-cage fault does not reach the interior.** 2-D Laplace (`laplace.py`, 0.5 mm grid, FR4 potential linear between rings): with any resistor shorted, the chain open at either end, or all rings at 0, the duration changes by < 1.5 % beyond 30 mm from the board and the tilt by < 0.003 beyond 60 mm. Depth is lost only within ~10-15 mm.
4. **A uniform voltage error cannot shorten the gap.** The product v x T is the depth, whatever the voltage. This is an argument, not a measurement.
5. **The sign is wrong for a detached cathode region.** The x > 0 half of D is faster (+6 %) and shorter in time (-12 to -16 %). A region that loses contact has a lower field, so it is slower and longer (model at 85 % of HV: +11 %).

## Tilt of the drift lines (`tilt2.py`, `tilt3.py`)
Fit of t = j (1 + s0 + sig lnT) + beta grad(lnT) + plane to the two-chamber lines.
| | sig x / y | beta x / y (mm) |
|---|---|---|
| foil ripple, expected (b 0.65-0.96) | -0.4 to -0.5 | -9 to -7.5 |
| cathode-potential ripple, expected | -1 | -22 to -15 |
| gas; lost charge, expected | -1; 0 | 0; 0 |
| A | -0.58 / -0.43 | -8.9 / -7.2 |
| C | -0.31 / -0.42 | -8.2 / -7.3 |
| D | -0.47 / -0.49 | -12.5 / -1.8 |
Honest errors, from flipped and rotated maps: 0.2-0.3 on sig, 2-4 mm on beta. A and C behave as a rippled foil. D's mean (-7) agrees with a foil and is ~3 sigma from a potential ripple, but D's two views disagree with each other, so this is weak evidence.
After its angle map, D points at the capsule as well as A and C (w68 12.2 mm; A 12.1, C 12.6). Before it, D's cell-to-cell tilt is larger (rms 0.030; A 0.016, C 0.020). Near the frame D shows no excess tilt over A and C (`edge.py`), but D has no lines at x > 160 mm.

## A check that does not use T (`gas.py`)
The chambers are in series A -> B -> C -> D, so D should be no drier than C. From v_ang and 700 V / gap on Magboltz 90/10: A 0.245 %, C 0.579 %. D with 26.1 mm gives 0.706 %, near the ~0.75 % expected if each chamber adds the same water. D with 29.6 mm gives 0.542 %. D's halves give one gas with their own gaps (0.662 / 0.701 %) and two gases with 29.6 mm (0.547 / 0.467 %). "Not drier than C" alone gives a gap below ~28.8 mm, only ~1.5 sigma from 29.6. The equal-ingress step is an assumption.

## Not decided
- Whether 700 V reached the cathode: only the supply is monitored. This cannot matter for v x T (point 4).
- Surface charge on the FR4; a combination of two faults.
- The absolute level of D's mean gap: my tests address the cause and the variation, not the average over the dead regions.

## What would change my mind
A D duration map that changes with drift voltage in shape, tilts in both views of D near twice those of A and C, or a true v_ang 13 % higher.

# Round 2: foil closer, or 3 mm lost sharply at the cathode?

**1. Drift scans** (pred_scan.py). Runs 58, 61 and 64 (200-700 V, all chambers together, beam singles) and run 54 (beam-off cosmics, D 800 V, A 600 V) exist on EOS. They cannot separate the two cases: with D's water free, T(V) differs by at most 1.3 % between 200 and 800 V, below the ~2 % systematics of T. Predicted only; the runs were not processed.

**2. Gas order** (order.py).
- Source for A -> B -> C -> D -> exhaust: Dylan, 2026-07-18 (memory july-drift-window-daisychain, "told by user ... not in run_config"), and the 30 July handoff section 4.3d ("confirmed"). The original message is not in the transcripts on this desktop. I found no photo, no logbook entry and no record of a change.
- Water of D minus water of C, with C's gap uniform in 28.0-29.4 mm, collected column 26.5 +- 0.7 mm, 1 % on the field and 1 % on the Magboltz velocity:

| route | foil at 26.5 mm | sharp loss, electrodes 29.6 mm |
|---|---|---|
| durations | +0.099 +- 0.077 % (P wetter than C 0.90) | -0.036 +- 0.049 % (0.24) |
| v_ang (2 % on D, 1 % on C) | +0.094 +- 0.047 % (0.98) | -0.040 +- 0.033 % (0.11) |

- So the order alone disfavours the sharp loss by 0.7-1.2 sigma. My round-1 "~1.5 sigma" was too strong. Bayes factor foil : loss = 4-9 if the C -> D step is anywhere between 0 and 1.5 times the mean A -> C step, and 1.5-3 if it is below half of it. Only an equal step would decide it (loss needs -0.2 +- 0.3 steps, foil +0.6 +- 0.5).
- Time (8 water bins, T_C 1003 -> 898 ns): no discrimination. Constant step: chi2 6.1/7 (foil, +0.090 %) and 6.6/7 (loss, -0.044 %). Proportional: 9.1 and 6.2.

**3. A physical 3 mm loss** (cath.py: electrodes 29.5 mm, patch of the cathode at another potential; v x T measured, not assumed).
- Patch 60 mm or wider at 0.2-1.2 of HV: all 29.5 mm collected, v x T = 29.1-29.5. Only T and v change.
- Depth is lost only for a patch near 0 V (<= 0.2 HV for 30 mm full width). Then 8-15 mm are lost and T is > 3 times longer. Narrow patches bias v x T down (half width 15 mm at 0.9 HV: 28.3; at 0.7: 25.4) but make T 11-44 % LONGER. D is shorter.
- Reason: without space charge the field between wide parallel surfaces is uniform, so either the whole depth is collected or none. A 3 mm dead layer needs ~2e-7 C/m2 of charge in the gas. Ion backflow (all of D's 0.76 uA mesh current, 2 % backflow assumed) gives ~1e-9, a 0.4 % effect.
- Copper that came off the foil and hangs 3 mm inside at HV is electrically the foil hypothesis. An insulating film hanging 3 mm inside would lose 3 mm, but it collects positive ions, which lowers the field below it: v would be even lower than in the sharp-loss case, so D would have to be drier still.

**Probabilities, given that the collected column is short:** mesh-cathode distance really shorter 95 %, sharp loss at the cathode 5 %. The gas gives a factor ~4. Most of the weight comes from point 3, i.e. from my prior of ~15 % or less for a mechanism I could not construct.
