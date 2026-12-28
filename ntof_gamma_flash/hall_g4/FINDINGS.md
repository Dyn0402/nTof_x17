# The prompt field outside the beam at the chambers (Geant4 model of the EAR2 collimator and hall): findings

> **Correction, 2026-12-27.** One run of the Phase-4 FLUKA dump has 100 000 protons, not 50 000 (checked in n_TOF's own output files).
> Every number here "with the absolute normalisation of the FLUKA files" is therefore 2 times too high. The numbers scaled to the measured neutron
> flux (x 0.43) and all shapes and ratios are not affected. On the correct absolute scale the factor to the measured flux is 0.86. **The tables in `results/` and the figures were made again on 2026-12-28 with the right scale; the text below still has the old numbers.**
> See `ntof_gamma_flash/README.md`.

Date: 2026-12-03. Code: this directory (`hall_g4.cc`, `make_source.py`, `run_jobs.py`, `analyze.py`, `report.py`,
`tables_md.py`, `fluka_pp.py`). Tables: `results/` (all of them in `results/tables.md`). Figures and the station
phase space: `$WORK_DATA/nTof_x17/gamma_flash/out/hall_g4/`. Runs, sources and the build:
`$WORK_DATA/nTof_x17/gamma_flash/hall_g4/`.

Numbers are per dedicated pulse of 8.5e12 protons. Unless stated, the normalisation is the absolute one of the
FLUKA phase space. Errors are statistical.

## The question

The flash is present with no target in the beam. The FLUKA phase space has no charged particle that leaves the
spallation target toward EAR2. The particles in the beam (neutrons and photons) must therefore make a field outside
the beam somewhere near the hall. We want this field at the chambers: the species, the energies, the arrival
times, the directions, and where the field is made.

## What was built

- **Geometry**, from the active regions of n_TOF's own FLUKA input (`bkg_EAR2/ntof.inp`).
  - The second collimator: iron from 15.18 to 17.18 m, borated polyethylene from 17.18 to 18.18 m, steel-ball
    shielding out to r = 40 cm, in soil. The aperture follows the apertures of n_TOF's transport code (july2021).
  - The floor plug: borated polyethylene, a 4 cm lead ring, and lithiated polyethylene from 18.23 to 18.46 m out to
    r = 49 cm.
  - The bunker: a 40 cm concrete floor at 18.0–18.4 m, 50 cm walls, a 78 cm roof.
  - The beam dump above the roof.
  - The lead insert inside the pipe above the floor.
  - Not modelled: the door, the maze, ducts, other experiments' detectors, our own detectors.
- **Three configurations of the pipe in the hall**, because we do not know where the pipe ended around our setup.
  - `ours`: the pipe ends at 19.0 m with a 0.1 mm aluminium window and restarts at 20.0 m.
  - `ntof`: n_TOF's windows at 19.23 and 20.76 m.
  - `nopipe`: no pipe and no insert above the floor plug.
- **Source**: all 559 FLUKA files. Each particle is a point source that emits isotropically inside the 5° cone and
  is aimed at a disk at the entrance of the second collimator. Rays that miss the first collimator are dropped.
  Neutrons below 1 keV are not tracked. Tracks stop after 101 µs.
- **Physics list**: `Shielding`. A second run with `QGSP_INCLXX_HP` gives the model systematic.
- **Scoring**: every particle that enters a cylinder of radius 70 cm from 18.9 to 20.1 m, with where it was
  created and what started the chain. The chamber region is r = 20–45 cm and 19.3–19.7 m.

## Validation

- **Neutrons in the beam at 19.5 m.** Geant4 agrees with the optical transport within 5 % from 1 keV to 100 MeV
  (1.23 at 100–200 MeV, 1.31 above). The beam size agrees: half of the neutrons are within 10.8 mm of the axis,
  against 10.9 mm.
- **Photons in the beam.** They agree with the optical numbers in every time band.
- **Normalisation.** The model has 9.9e7 neutrons in the beam, and the measurement has 2.7e7. The model is
  therefore too high by a factor 1/0.27 overall, and by 1/0.43 at 10–200 MeV. **We multiply by 0.43 to compare
  with data, because neutrons above 10 MeV make the field.**
- **Neutrons outside the beam.** With n_TOF's pipe, at r = 20–30 cm, the model gives 140–150 neutrons/cm² per
  7e12 protons arriving within 1 µs. The published FLUKA value is about 80 (Weiß et al., NIM A 799).

## The prompt field at the chambers (`ours`, first microsecond)

| species | fluence (per cm²) |
|---|---|
| photons | 56 (12 / 38 / 6 at 0–50 / 50–200 / 200–1000 ns) |
| neutrons 0.05–1 MeV | 30 |
| neutrons 1–10 MeV | 39 |
| neutrons 10–100 MeV | 62 |
| neutrons above 100 MeV | 55 |
| protons | 1.9 (mostly 10–300 MeV) |
| electrons and positrons | 1.5 |
| pions, muons | about 0.003 each |

- The energy fluence is about 9e3 MeV/cm² in neutrons above 100 MeV, 3.6e3 in neutrons of 10–100 MeV, 180 in
  protons and 80 in photons.
- 80–100 % of the field goes upward. Of the prompt neutrons above 10 MeV, 80–90 % were born below the top of the
  floor plug.
- The fluence is roughly flat in radius from 5 to 50 cm.
- The fluence falls with height. At r = 20–45 cm the prompt neutron fluence above 50 keV is about 650 at 19.0 m,
  180 at 19.5 m and 97 at 20.0 m.

## Where the field is made

- **By which source particle.** Source neutrons of 20–100 MeV and source neutrons above 100 MeV each make about
  half of the ionisation. Prompt photons in the beam make about 4 %. Neutrons of 1–20 MeV make about 4 %.
- **Where the source particle first interacts.** The walls of the collimator aperture give most of the neutrons
  (90 of 147 per cm² in 50–200 ns) and about half of the ionisation. The lower pipe with its lead insert gives 38
  per cm². The floor plug gives 12 per cm². The air of the hall gives about a third of the ionisation. The walls,
  the roof and the dump give less than 1 %.
- **Which part of the beam.** More than 99.9 % comes from rays that enter the aperture of the collimator
  (r < 3.5 cm at its entrance). The face of the collimator contributes less than 0.1 %.
- **The protons.** Two thirds of them are created in the lithiated polyethylene of the floor plug. They have tens
  to hundreds of MeV.

## Ionisation in a chamber

The hall model does not contain the chambers. Two estimates are available.

1. The model's own estimate (track length in 3 cm of gas over 1440 cm², W = 26 eV): 8.3e6 ± 0.8e6 primary
   electrons in the first microsecond. Protons give 5.4e6, heavier ions 1.5e6, neutron recoils in the gas 0.9e6,
   electrons 0.5e6 and photons 0.07e6. By time: 1.3e6 at 0–50 ns, 6.4e6 at 50–200 ns, 0.65e6 at 0.2–1 µs.
2. The fold of the field with the Geant4 response of the real chamber geometry (`../synthesis/budget.py`,
   `../g4/FINDINGS.md`): 9.3e6 primary electrons. Neutrons give 4.7e6 (their conversion in the readout board and
   the frames is now included), protons 3.9e6, photons 0.5e6 and electrons 0.2e6.

3. The full chain (`../g4/FINDINGS.md`, last section): every particle of the station phase space is started in
   the Geant4 model of the setup. The field outside the beam gives 1.2e7 primary electrons per chamber (1.3e7 in
   chamber A). This is higher than the fold because the fold has no response for neutrons that enter at an angle
   through the frames, and it bins the energies coarsely. With the particles in the beam, the total with no target
   is 1.6e7.

With the factor 0.43, the full chain gives **7.0e6 primary electrons per chamber per dedicated pulse with no
target** (1.6e7 with the absolute normalisation). The measured charge with no target is about 2.3e7 (1.5e7 to
3.4e7). **The model gives the right kind of field and falls short of the measured charge by a factor of about 1.4
to 3.**

## 20 mm of lead in the beam, far upstream

| at the chambers | with lead / without |
|---|---|
| prompt ionisation | 0.75–0.85 |
| photon fluence | 0.71–0.81 |
| neutron fluence | 0.78–0.89 |
| photons in the beam, for comparison | 0.21 |

The first number of each range uses the total cross section of lead for neutrons, and the second uses the
nonelastic cross section only. The measured ratio is 0.79 (0.69–0.90, `../charge_configs/FINDINGS.md`). The model
reproduces it because neutrons make the field. A field made by the prompt photons would fall to about 0.2–0.4.

## Systematics and what is missing

- **Physics model.** With INCL++ (source neutrons above 10 MeV), the neutron fluence falls by 20 %, the photon
  fluence by 47 % and the proton fluence by 30 %.
- **Pipe hardware.** The three pipe configurations differ by a factor 1.6 in ionisation (2.3 in the model's own
  estimate). Our real pipe ends are not known.
- **The floor plug and the insert.** Their dimensions come from the FLUKA input and were not checked against a
  drawing.
- **Not modelled.** Secondaries from the first collimator, neutrons below 1 keV, late capture photons, our
  detectors and their supports.
- **Rotation of the bunker** about the beam axis: the sign was not verified, so all results are averages over the
  azimuth.

## What this does not establish

- The absolute size of the field to better than a factor of a few. The full chain is short of the no-target charge
  by a factor 1.4 to 3.
- The profile across a chamber. The fluence falls by about a factor 2 with height across a chamber. The full chain
  confirms that the charge then falls by 12 ± 2 % per 10 cm of height. The measured charge profile along the height
  is flat within 10 % (`../dream_lowgain/FINDINGS.md`). The real field with no target is therefore more uniform
  than the modelled one.
