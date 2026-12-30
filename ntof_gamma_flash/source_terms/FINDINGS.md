# What is in the beam at the station per proton pulse: findings

> **Correction, 2026-12-27.** One run of the Phase-4 FLUKA dump has 100 000 protons, not 50 000 (checked in n_TOF's own output files).
> Every number here "with the absolute normalisation of the FLUKA files" is therefore 2 times too high. The numbers scaled to the measured neutron
> flux (x 0.43) and all shapes and ratios are not affected. On the correct absolute scale the factor to the measured flux is 0.86. **The tables in `results/` and the figures were made again on 2026-12-28 with the right scale; the text below still has the old numbers.**
> See `ntof_gamma_flash/README.md`.

Date: 2026-12-03. Code: `fluka_dump.py`. Tables: `results/`. Input: n_TOF's phase-4 FLUKA phase space of the
third-generation target, 559 runs of 100 000 protons (5.6e7 protons; the text said 50 000 until 2026-12-30), copied from
`/eos/experiment/ntof/simul/phase4/data_fluka_4.5.1/` to `$WORK_DATA/nTof_x17/gamma_flash/fluka/ph4/`.

## The question

We want the number, the energy and the arrival time of the particles that the proton pulse sends up the EAR2 beam
line to our station at 19.5 m. These are the candidates for the source of the flash. A dedicated pulse has
8.5e12 protons and is the reference everywhere below.

## What the FLUKA files contain

n_TOF's simulation writes every particle that leaves the target assembly upward, inside the 16 cm radius EAR2 tube
and within 5° of the vertical. The user routine (`mgdraw_EAR1_EAR2-Target3.f`) writes any particle type. The
electromagnetic cascade is transported (electrons above 300 keV, photons above 100 keV), with leading-particle
biasing, so photons carry weights.

The files hold two species only.

| species | per proton | records |
|---|---|---|
| neutrons | 0.252 | 7.03 M |
| photons | 0.0147 | 0.25 M |

**No charged particle leaves the target toward EAR2 in 2.8e7 simulated protons.** A charged particle at the
station is therefore made on the way or in the hall. It does not come from the target.

## In the beam at 19.5 m

We carry each particle to the station with the optical transport of `ear2_beam/optical_transport.py` (straight
rays through the collimator apertures, isotropic emission inside the 5° cone).

Neutrons, per dedicated pulse:

| energy | in the beam (optical, absolute) |
|---|---|
| below 1 eV | 1.7e7 |
| 1 eV – 1 keV | 1.3e7 |
| 1 – 100 keV | 1.4e7 |
| 0.1 – 1 MeV | 2.9e7 |
| 1 – 10 MeV | 2.2e7 |
| 10 – 100 MeV | 4.5e6 |
| 100 – 200 MeV | 1.1e6 |
| above 200 MeV | 3.3e5 |
| total | 1.0e8 |

The measured number with the small collimator is 2.2e7 per 7e12 protons, which is 2.7e7 per dedicated pulse. The
optical estimate is therefore 3.8 times too high. The measured numbers at 10–100 MeV (1.66e6 per 7e12 protons) and
at 100–200 MeV (4.6e5) are lower than the optical estimate by factors of 2.2 and 2.0. The isotropic-cone assumption
and the collimator radii are the likely causes. **We rescale to the measurement: about 2.0e6 neutrons at
10–100 MeV, 5.6e5 at 100–200 MeV and roughly 1.5e5 above 200 MeV per dedicated pulse are in the beam.**

Photons, per dedicated pulse (optical, absolute; the same rescaling would divide these by 2 to 4):

| arrival after the first photon | number | energy carried | mean energy |
|---|---|---|---|
| 0 – 50 ns | 2.2e6 | 3.7 TeV | 1.7 MeV |
| 50 – 200 ns | 1.6e5 | 0.15 TeV | 1.0 MeV |
| 0.2 – 1 µs | 1.0e5 | 0.15 TeV | 1.5 MeV |
| 1 – 10 µs | 3.8e5 | 0.63 TeV | 1.6 MeV |
| 10 – 100 µs | 1.3e6 | 2.3 TeV | 1.8 MeV |
| 0.1 – 1 ms | 1.2e6 | 1.8 TeV | 1.5 MeV |

The prompt photons are soft: 1.3e6 are at 0.1–1 MeV, 8.3e5 at 1–3 MeV, 2.1e5 at 3–10 MeV, 1.7e4 at 10–100 MeV and
1.8e3 above 100 MeV.

Arrival times at 19.5 m. A photon arrives 65 ns after the protons hit. A neutron arrives later by 35 ns at 300 MeV,
86 ns at 100 MeV, 0.26 µs at 20 MeV, 0.38 µs at 10 MeV, 1.35 µs at 1 MeV and 4.4 µs at 0.1 MeV.

## What this means for the flash

The chambers stand outside the beam, 24 cm from the axis. A particle in the beam deposits nothing in a chamber
unless something scatters it or converts it.

- **Prompt photons in the beam cannot make the flash through the capsule.** About 2e6 photons carrying 4 TeV pass
  the capsule. The capsule walls are thin, so a few percent of the photons interact. Each chamber covers about a
  tenth of the solid angle. A photon that crosses a chamber leaves an electron track in the gas with a probability
  of 1e-3 to 3e-3. This gives 1e4 to 1e5 primary electrons per chamber. The supply current implies about 1e7 to
  1e8. In addition the flash is present with no target in the beam.
- **The energy that the beam carries past the station is in the fast neutrons.** The neutrons above 10 MeV carry
  about 2e8 MeV per dedicated pulse after rescaling, against 4e6 MeV for the prompt photons. A flash of 1e7 to 1e8
  primary electrons needs 0.3 to 3 GeV deposited in the gas of one chamber, which is about 1e-6 to 1e-5 of the
  energy of the fast neutrons in the beam.

## What this does not establish

- The field outside the beam. The optical transport gives only what passes every aperture without touching
  anything. What the collimator, the pipe, the floor and the dump scatter into the hall is the subject of
  `../hall_g4/`.
- The absolute photon number in the beam. It inherits the isotropic-cone assumption and has no measurement to
  check it.
- Charged particles made by the beam on the way (in windows, air and the collimator).
