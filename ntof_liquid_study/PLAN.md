# The n_TOF liquid scintillators: what went wrong, and how to build them right

Started 2026-12-04 at Dylan's request: "a dedicated and thorough study of the liquid scintillators we used at n_TOF to
understand exactly what is wrong and how to fix it in a new production", with full Geant4 and any other simulation
framework. The new production is the 70 L of JUNO liquid for LNL (`lnl_x17/liquid/LIQUID_PLAN.md`). The facts and the
unknowns are in `LEDGER.md`.

The dataset is final: every question about the n_TOF cells is answered from the data we have, from simulation and from
the literature. For the new cells, the plan ends in a bench test at LNL (§4), which is a new measurement on new hardware,
not on the n_TOF chambers.

## 1. The question, split in two

1. **Diagnosis.** How much light did each cell make per MeV, where on its face, and which part of the cell lost the
   rest? Candidates:
   - H1 the reflector in contact with the liquid (bare Al, tarnished Al, or CFRP/epoxy);
   - H2 the liquid itself (attenuation, quenching; months in a CFRP can, oxygen);
   - H3 the geometry (2 cm slab, funnel, one 1.5" PMT on one edge);
   - H4 air in the cell (C and B stand with the PMT on top);
   - H5 the PMT (gain, QE) and the read-out (threshold in photoelectrons);
   - H6 the bulge (6.5 L in a 3.9 L can): a liquid layer of variable depth.
2. **Design.** For the 70 L: which wall, depth, segmentation and PMTs give the most light and the best uniformity for
   the X17 leptons, and what to test on the bench before building.

## 2. Observables (all from existing data)

| | observable | constrains | where |
|---|---|---|---|
| O1 | single-photoelectron charge per channel | mV ↔ pe | `data/spe_tail.py` (done) |
| O2 | muon efficiency over the face (A, C, D) | the light map: H1, H2, H3, H4, H6 | C4 `liquid_tagged.parquet` |
| O3 | muon amplitude above threshold | pe per MeV | C4 |
| O4 | the mean pulse shape (fast peak, 30–150 ns tail) | photon path lengths (reflections) and the scintillator's decay | `data/spe_tail.py` mean waveforms |
| O5 | beam-response maps (scint_stack), source runs of 07-28 | cross-checks | `ntof_scint_stack`, `mx_july_beam_qa` |

## 3. Simulation

- **`g4/lsopt`**, a standalone Geant4 11.4 optical simulation (this study). Geometry `ntof` is the cell as built:
  slab, bulge domes, funnel, neck, wetted PMT window, and an optional air bubble placed by gravity. Geometry `box` is a
  bar or slab with clear acrylic walls, an air gap and a wrap, or a reflector in contact with the liquid, with PMTs on
  the ends. Optics: LAB + PPO + bis-MSB (emission, absorption, Rayleigh, bis-MSB re-emission, Birks), Al with its
  complex refractive index, borosilicate window, bialkali QE. Sources: muons over the face, γ and e⁻, optical photons.
- **`g4/scan_ntof.py`** runs named configurations; **`compare_c4.py`** fits each one to O2 with one free light scale.
- **Independent cross-check:** the Python ray-trace of the earlier toy (`lnl_x17/liquid/toy/optics_liquid.py`) on the
  same geometries; the two must agree on the ratios between designs.
- **Physics with the chosen design:** MX17_Full_Geant (lxplus) with liquid bars behind the SiPM wall, as task S14 of
  `lnl_x17/planning/plan.py`.

## 4. Steps

1. ~~SPE calibration from raw waveforms (O1).~~ Done 12-04: a muon makes ~15 pe near the PMT; the threshold was 8–13 pe.
2. The as-built model against O2 with one free scale, for H1–H6 one at a time; then the best combination. (in progress)
3. The pulse shape (O4) against the model's photoelectron arrival times, as an independent test of the reflector.
4. Write down the diagnosis with what it does not rule out.
5. Design scan for the new cells with the model calibrated on step 2: wall type and wrap, depth, bar width, PMT size and
   number, both ends; the response to X17 leptons (energy resolution, uniformity, timing).
6. Bench test specification for the first prototype bar at LNL.

## 5. Where it stands (2026-12-04, end of the first session)

Done: SPE (step 1); lsopt; the comparison on the rebuilt y-up C4 table for every configuration h1–h4 and all three
cells (`compare_c4.py` per cell, `merge_compare.py`); pulse shape (step 3); the diagnosis (FINDINGS 3–8); design scan
d1 and the electron response e1/e2 (`eresp_ana.py`); figures; `report.html` with verdict and limits.
Next:
1. **Ask Pierfrancesco** what the liquid was (fluor? PPO/bis-MSB concentrations), the fill volume (4 L or 6.5 L),
   the PMT model, and what the liquid touches inside (Al liner, coating, bare CFRP). Then redo the s prior.
2. Get the cell STEP (`~/x17/LS_Stuff/LS X17.step`, on the laptop) and check funnel, neck and bore against `SimConfig`.
3. If no fluor: add an undoped-LAB emission (UV, slower, low yield) to lsopt and refit.
4. The slow tail (2× the model beyond 60 ns) and the C amplitude tail: PMT afterpulses or a larger slow component.
5. Physics with the chosen design (3 mm front wall, acrylic + air gap + wrap, 3" both ends) in MX17_Full_Geant on
   lxplus (LCG_109 has Geant4 11.4.0).
6. Bench test specification for the first prototype bar at LNL (step 6).
