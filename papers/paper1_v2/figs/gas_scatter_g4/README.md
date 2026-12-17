# gas_scatter_g4: multiple scattering in the drift gas (Paper I v5, `fig:gasscatter`)

A minimal standalone Geant4 application. It sends one particle at normal incidence through a slab of the bench drift
gas and writes the step points of the primary. It feeds `../make_gas_scatter_g4.py`, which builds it, runs it, and
makes the figure `../out/gas_scatter_g4.{pdf,png,json}`.

## What is simulated

- **Geometry.** A vacuum world (`G4_Galactic`) and one box of gas, 30.0 mm thick along z (the design drift gap) and
  1 m x 1 m transverse. The primary starts 1 um in front of the slab, moving along +z.
- **Gas.** Ar/iC4H10 95/5 by volume at 1 atm and 20 C: `G4_Ar` (1.662 mg/cm3) and isobutane built from C4H10
  (2.489 mg/cm3, I = 48.3 eV), mixed by mass (w_Ar = 0.927), density 1.703 mg/cm3. Geant4 gives X0 = 119.73 m, the
  same as `../mcs_common.py` (119.7 m).
- **Physics.** `G4EmStandardPhysics_option4`, the most accurate standard EM option at low energy: Goudsmit-Saunderson
  multiple scattering with the Mott correction for e+- below 100 MeV, WentzelVI with single Coulomb scattering for
  muons. `G4StepLimiterPhysics` with a `G4UserLimits` max step (default 0.1 mm) in the gas, so the path is sampled at
  least every 0.1 mm. Secondaries are killed at birth (only the primary is recorded).

## Build and run

```bash
source /home/dylan/Software/geant4-11.4.3/bin/geant4.sh
mkdir -p /tmp/gas_scatter_g4_build && cd /tmp/gas_scatter_g4_build
cmake -DCMAKE_BUILD_TYPE=Release <repo>/papers/paper1_v2/figs/gas_scatter_g4 && make -j4
./gas_scatter_g4 e- 3 100000 e3.bin 1000 30 0.1     # particle, T [MeV], events, output, seed, gap [mm], max step [mm]
```

About 0.5 ms per event. `make_gas_scatter_g4.py --rerun` does all of this for e- at 3-16 MeV, mu- at 4 GeV and two
step-limit checks (1 mm, 30 mm) in parallel (~2 min on the desktop), summarises each run into
`$WORK_DATA/claude-jobs/gas_scatter_g4/g4_<tag>.npz` and deletes the ~400 MB binary.

## Output format (binary, little-endian, one record per event)

`int32 npts`, `int32 status` (0 stopped in the gas, 1 left downstream, 2 backscattered, 3 left through a side),
`float32 T_entry, T_exit` [MeV], `float32 max_defl` [rad] (largest change of direction in one step),
`float32 ux, uy, uz` (exit direction), then `npts x (x, y, z)` float32 [mm]: the entry point and the post-step point of
every step of the primary in the gas, z measured from the entry face.
