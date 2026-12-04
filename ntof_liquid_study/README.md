# ntof_liquid_study — the n_TOF liquid scintillators: what went wrong, and how to build them right

Started 2026-12-04. Plan: [`PLAN.md`](PLAN.md). Facts and unknowns: [`LEDGER.md`](LEDGER.md). Findings:
[`FINDINGS.md`](FINDINGS.md). Outputs: `$WORK_DATA/ntof_liquid_study/` (desktop ucla disk; regenerable from the code and
the inputs below).

## Pieces

| | what | run |
|---|---|---|
| `data/spe_tail.py` | single photoelectrons, main-pulse areas and mean pulse shapes from raw liquid waveforms (flash_pull ROOT files) | `python -m ntof_liquid_study.data.spe_tail <flash_*.root> --out <dir>` (`SPE_THR=1.3` for the 1.3 mV search) |
| `data/spe_summary.py` | the pe calibration per cell → `spe/spe_calib.json` | `python -m ntof_liquid_study.data.spe_summary` |
| `g4/` | **lsopt**, the Geant4 11.4 optical simulation of a cell (as built, or a bar/box design) | see below |
| `g4/scan_ntof.py` | named configurations of the n_TOF cell, muons over the face | `python3 ntof_liquid_study/g4/scan_ntof.py h1` |
| `compare_c4.py` | each configuration against the C4 cosmic-muon data, one free light scale | `python -m ntof_liquid_study.compare_c4 <scan dir> [configs]` |
| `ampmodel.py` | synthetic pulses of N photoelectrons from a model's own photon times and the measured SPE shape (amplitude, threshold) | used by `compare_c4.py` |
| `data/c4_rebuild.py` | the C4 cosmic-muon table rebuilt on y-up tracks (the shared one has v mirrored) | `python -m ntof_liquid_study.data.c4_rebuild` |
| `merge_compare.py` | merges per-cell `compare_c4.py` runs (`--out compare/arm_X`) into `compare/all` | `python -m ntof_liquid_study.merge_compare` |
| `pulse_shape.py` | the mean muon-sized pulse, data against the model's photoelectron times | `python -m ntof_liquid_study.pulse_shape <scan dir> <configs> --arm A` |
| `g4/scan_design.py`, `design_ana.py` | light collection of the candidate bars (set d1), electron response (sets e1, e2) | `python3 ntof_liquid_study/g4/scan_design.py d1`; `python -m ntof_liquid_study.design_ana` |
| `eresp_ana.py` | photoelectrons and resolution of the bars for 3–12 MeV electrons | `python -m ntof_liquid_study.eresp_ana` |
| `make_figures.py`, `make_report.py` | figures and `report.html` (with `report/verdict.html`, `report/limits.html`) | `python -m ntof_liquid_study.make_figures && python -m ntof_liquid_study.make_report` |

Python runs with the repo's `.venv`, from the repo root.

## Inputs

- Raw liquid waveforms: flash_pull files `/eos/experiment/ntof/data/x17/flash_tail/<run>/flash_<run>_<idx>.root`. Four
  are used (224460_0050, 224620_0043, 224700_0056, 224712_0019), copied to `$WORK_DATA/ntof_liquid_study/raw/` (the last
  one is in `/media/dylan/data/x17/scint_stack/recovery/raw/`).
- Cosmic muons through the cells: **`$WORK_DATA/ntof_liquid_study/c4/c4/liquid_tagged.parquet`**, rebuilt by
  `data/c4_rebuild.py` with `ntof_calorimetry` on the y-up cosmic tracks. The shared table
  `/media/dylan/data/x17/calorimetry/c4/liquid_tagged.parquet` (2026-10-08) has v mirrored: do not use it for cell C.

## lsopt (Geant4)

```bash
cd ntof_liquid_study/g4 && mkdir -p build && cd build
cmake -DGeant4_DIR=$HOME/Software/geant4-11.4.3/lib/cmake/Geant4 -DCMAKE_BUILD_TYPE=Release .. && make -j8
source ~/Software/geant4-11.4.3/bin/geant4.sh
./lsopt --out x.root --n 1000 --threads 14 --set geom=ntof --set src=muon --set src_random_face=1
```

Every parameter is a key of `include/Config.hh` (`--set key=value`); the full set is written to `<out>.cfg`. The output
ntuple `ev` has one row per event: the source position and direction, the energy deposited in the liquid, the numbers of
scintillation, Cherenkov and re-emitted photons, the photoelectrons per PMT and their arrival times.

**Gotchas**
- Never run more than one `compare_c4.py` into the same `--out`: it merges into `summary_all.csv` there.
- The rough-liner run (`ground`, `metal_finish=ground`) hung at 20k muons with no output; it is not in the scans.
- The scans run at `ly=1000` with Cherenkov off, so that every count scales by 10 to the nominal 10 000 photons/MeV.
  Cherenkov light adds ~3 % at full yield.
- `geom=ntof` builds the liquid as a G4MultiUnion (slab, two half-ellipsoid domes, funnel, neck); an air bubble is the
  part above a level found by Monte Carlo volume. `G4Ellipsoid` treats a cut of 0 as "no cut", so the dome cuts are
  explicit.
- A photon is detected when it is absorbed at the glass → photocathode border surface (QE × collection); a photon that
  enters any volume without a refractive index (the container) is absorbed, so the only reflectors are the border
  surfaces that are defined.
