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
| `pulse_shape.py` | the mean muon-sized pulse, data against the model's photoelectron times | `python -m ntof_liquid_study.pulse_shape <scan dir> <configs> --arm A` |

Python runs with the repo's `.venv`, from the repo root.

## Inputs

- Raw liquid waveforms: flash_pull files `/eos/experiment/ntof/data/x17/flash_tail/<run>/flash_<run>_<idx>.root`. Four
  are used (224460_0050, 224620_0043, 224700_0056, 224712_0019), copied to `$WORK_DATA/ntof_liquid_study/raw/` (the last
  one is in `/media/dylan/data/x17/scint_stack/recovery/raw/`).
- Cosmic muons through the cells: `/media/dylan/data/x17/calorimetry/c4/liquid_tagged.parquet`
  (`ntof_calorimetry/liquid_salvage.py`).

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
- The scans run at `ly=1000` with Cherenkov off, so that every count scales by 10 to the nominal 10 000 photons/MeV.
  Cherenkov light adds ~3 % at full yield.
- `geom=ntof` builds the liquid as a G4MultiUnion (slab, two half-ellipsoid domes, funnel, neck); an air bubble is the
  part above a level found by Monte Carlo volume. `G4Ellipsoid` treats a cut of 0 as "no cut", so the dome cuts are
  explicit.
- A photon is detected when it is absorbed at the glass → photocathode border surface (QE × collection); a photon that
  enters any volume without a refractive index (the container) is absorbed, so the only reflectors are the border
  surfaces that are defined.
