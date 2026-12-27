# The n_TOF liquid cells: what we know, and what we do not

Started 2026-12-04. This ledger lists every fact about the four liquid-scintillator cells that the study uses, where it
comes from, and how sure it is. A fact marked **unknown** is a free parameter of the simulation or a question for
Pierfrancesco. The dataset is final, so nothing here can be measured again on the n_TOF cells themselves.

## 1. The cell

| quantity | value | source | confidence |
|---|---|---|---|
| outer slab | 451.2 × 450.6 × 21.2 mm | STEP "LS X17.step" (Shapr3D, 2026-06-10) via MX17_Full_Geant `SimConfig.hh` | good |
| wall | 2.6 mm CFRP: "2.0 structural + 0.6 liner" | same | the layer order is **unknown** |
| inner surface | a 40 µm Al liner | `SimConfig.hh` comment | the photo in `LS_handling.docx` (Figure 1, an opened cell half) shows a **mirror-like lining on the large face**, and **bare black carbon weave at the funnel joint and along the edges**. So part of the wall the liquid touches is dark CFRP |
| interior slab | 446 × 448 × 16 mm | wall subtracted | good |
| funnel | 90 mm loft from the slab edge to the neck | STEP | good (modelled as a G4Trd) |
| neck | Ø50 mm outer, Ø44.8 mm bore, 129.7 mm long | STEP | good |
| PMT | inserted halfway into the neck, window wetted by the liquid | STEP, MX17 model | the depth is a guess (`ntof_pmt_insert = 0.5`) |
| PMT model | about 1.5", envelope Ø44 mm | fits the bore | **unknown** model; photocathode Ø34 mm assumed. The handling procedure says "2-inch PMT, plastic housing, 2 per stack", which does not fit a Ø44.8 mm bore |
| fill | 6.5 L per cell | MX17 model, run report | how it was measured is **unknown**. The handling procedure specifies "≈ 4 L (± 0.25 L), i.e. the internal volume of the cell" (it does not mention the expansion volume; corrected 2026-12-27). So either the cells took 2.5 L more than designed (the bulge), or the 6.5 L includes the expansion volume and spills |
| bulge | the faces swelled; 12.5 mm per face if the 6.5 L is exact | run report ("swelled transversely"), volume arithmetic | the shape of the bulge is **unknown** (modelled as two half-ellipsoids) |
| liquid thickness | 16 mm at the edges, ~41 mm at the centre (if bulged as modelled) | above | the C4 study assumed 18 mm everywhere |

The STEP file itself was in `~/x17/LS_Stuff/LS X17.step` (`MX17_Geant/design/GEOMETRY_FROM_CAD.md`). Searched
2026-12-04 and **not found** on the desktop, in lxplus home, or as an attachment in the CERN, Hotmail, UCLA and Gmail
mailboxes (the only STEP from Pierfrancesco is the plastic paddle, "Fwd: Disegni 3D", 25 June). The WeTransfer link of
"3D drawings of whole apparatus" (30 March) has surely expired. It is probably on the laptop.

## 2. Orientation and placement (survey of 2026-07-17/18)

| cell | orientation | PMT | down in the cell frame |
|---|---|---|---|
| A, D | horizontal (neck along +u) | at +u, on the side | cell +x |
| B, C | vertical (neck up) | on top | cell −y |

Cell frame of the simulation: x = u (slab width), y = v (long axis, neck at +y), z = depth. For A and D the arm frame
maps as cell y = u, cell x = −v. For C, cell x = u, cell y = v.

## 3. The liquid

| quantity | value | source | confidence |
|---|---|---|---|
| name | "the JUNO liquid", collected from Germany in two shipments, at CERN on 13 July | run report | good |
| recipe | LAB + 2.5 g/L PPO + 3 mg/L bis-MSB (the JUNO recipe) | assumed | **in doubt**: the LS handling procedure names only the solvent (below) |
| solvent | "SASOLAB® C12H Alkylate (linear alkylbenzene, LAB)", 0.86 g/cm³ | `LS_handling.docx` (draft 0.0, 2026-06-17, D. Neff / P.F. Mastinu; CERN mail "LS handling", 17 June) | the document mentions **no fluor** (PPO, bis-MSB). Undoped LAB would give far less light: check what was actually mixed |
| light yield | ~10 000 photons/MeV for JUNO LS | literature | the n_TOF batch is **unknown** |
| attenuation | > 20 m at 430 nm for JUNO-grade LAB | literature | the batch after months in a CFRP can is **unknown** |
| nitrogen purge | | | **unknown** |
| filled | 13 July (two cells), 14 July (two cells) | run report | good |

## 4. Read-out and trigger

| quantity | value | source |
|---|---|---|
| HV | 2000 V on all four (CAEN card 08, ch 0–3, set 2026-07-18) | `nTof_x17_DAQ/run_config_beam.py` |
| digitiser | n_TOF DAQ, 1 GS/s, 0.0306 mV per count, signed int16 | `ntof_scint_recovery/common.py`, flash_pull |
| noise | 0.57 mV rms on all four | `data/spe_tail.py` (this study) |
| zero suppression | 16 (A, B), 18 (C), 17 (D) mV | C4, `ntof_calorimetry` |
| in the trigger | only 13–14 July; out of it for the whole production | run report |

## 5. Measured in this study

**The single photoelectron** (`data/spe_tail.py`, `data/spe_summary.py`; 4 flash-tail files from runs 224460, 224620,
224700, 224712). Isolated small pulses in the tails of recorded liquid pulses and before the trigger have the same size
in all four runs, and their size does not depend on the size of the pulse they follow. They are single photoelectrons.

| cell | SPE area | SPE amplitude | PMT gain | ZS threshold | muon MPV (C4) |
|---|---|---|---|---|---|
| A | 13.4 mV·ns | 4.0 mV | 1.7 × 10⁶ | 16 mV = 8 pe | 27.8 mV = 15 pe |
| B | 18.8 | 5.7 | 2.4 × 10⁶ | 16 mV = 5 pe | not measured |
| C | 9.9 | 2.7 | 1.2 × 10⁶ | 18 mV = 13 pe | 22.8 mV = 18 pe |
| D | 10.6 | 2.7 | 1.3 × 10⁶ | 17 mV = 13 pe | 20.3 mV = 15 pe |

The SPE spectrum is cut at the search threshold, so the mean SPE area is biased high and the pe counts are biased low,
by roughly 15–20 % (the 1.8 mV search gives 13–15 pe instead of 15–18 pe for the muon). A scintillation pulse spreads
its photoelectrons over several ns, so one photoelectron adds only ~2 mV to the amplitude of a muon pulse, about half of
an isolated SPE's amplitude. This is why the 16–18 mV threshold sits at 8–13 photoelectrons.

The C4 muon MPVs are fits to spectra that the threshold cuts just below the peak, so they are upper limits on the true
most probable value.

## 6. Earlier conclusions this ledger revises

- **"~1 pe/MeV, a muon makes 2–4 pe"** (`lnl_x17/liquid/LIQUID_PLAN.md` §2.2). That fit had pe/MeV and mV/pe as two
  free parameters, and they are degenerate. The measured SPE fixes the second one: a muon near the PMT makes ~15 pe,
  and the threshold sits at 8–13 pe.
- **"18 mm of LAB"** (C4, `ntof_calorimetry/PLAN.md`). If the cells held 6.5 L, the centre held ~41 mm, so a muon
  deposits 2.5× more there than at the edge.
- **"C shows no rise toward its PMT"** (C4, the scint-stack note before 10-14). The C4 table of 2026-10-08 was built
  from cosmic tracks of the stage-3 y-mirror window, so v (C's PMT axis) is mirrored and the "certainly crossing"
  selection used the mirrored v. `Y_FLIP_AUDIT.md` row 3 already found the flip on the scint-stack maps (C rises toward
  its top PMT, like A and D), and row 14 lists `ntof_calorimetry` as not yet rerun. This study rebuilds the cosmic C4
  table on the y-up tracks into its own directory (`data/c4_rebuild.py`) and uses only that one.

