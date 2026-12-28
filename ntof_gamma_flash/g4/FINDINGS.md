# Response of the chambers to candidate flash particles (Geant4): findings

> **Correction, 2026-12-27.** One run of the Phase-4 FLUKA dump has 100 000 protons, not 50 000 (checked in n_TOF's own output files).
> Every number here "with the absolute normalisation of the FLUKA files" is therefore 2 times too high. The numbers scaled to the measured neutron
> flux (x 0.43) and all shapes and ratios are not affected. On the correct absolute scale the factor to the measured flux is 0.86. **The tables in `results/` and the figures were made again on 2026-12-28 with the right scale; the text below still has the old numbers.**
> See `ntof_gamma_flash/README.md`.

Date: 2026-12-03. Analysis code and tables: this directory (`run_campaign.py`, `reduce.py`, `fold_neutrons.py`,
`make_figures.py`, `tables_md.py`; all tables in `results/`, the full set in `results/tables.md`). Figures:
`$WORK_DATA/nTof_x17/gamma_flash/out/g4/`. Raw ROOT files (1.9 GB): `$WORK_DATA/nTof_x17/gamma_flash/g4/`.

Simulation code: worktree `~/CLionProjects/MX17_Full_Geant_gflash`, branch `gamma-flash`, one local commit
`b59ce6a` on top of `main` (which has the EAR2 beam gun and the PAI gas fix). It is not pushed and not merged.

## The question

For each kind of particle that could make the flash, we want the number of primary electrons that one source
particle leaves in the drift gas of a chamber. With this response, a measured or simulated flux becomes a
predicted flash charge. We also want what distinguishes the candidates: the size of the individual deposits, the
time structure and where the tracks are born.

## What was built

- `--flash-source <particle> <T_MeV> beam|halo|iso`, `--target none`, and the gas `ArIso9010` (90/10).
  - **beam**: the particle is in the EAR2 beam, with the footprint of the beam-profile table, and starts 65 cm
    below the capsule.
  - **halo**: particles parallel to the beam (+y), uniform over ±60 cm with a hole of radius 3 cm on the axis.
    The fluence per source particle is 1/14,372 cm².
  - **iso**: an isotropic field, started inward with a cosine law from a sphere of radius 1 m.
- Each event is reduced in memory: totals per chamber, a breakdown by species and by the volume where the track was
  born, histograms in position and time, and Σq and Σq² for strip bands of 1.56 mm. Tracks are stopped after 0.1 s.
- 71 cases, about 31 core-hours. Every case has a statistical error of 5 % or less, except photons of 100 MeV in
  the beam with no target (23 %).
- W = 26 eV per electron on the deposited energy. There is no quenching of nuclear recoils.

Checks. A 1 GeV muon that crosses the gas perpendicularly leaves 298 electrons on average. An isotropic field of
1 MeV photons gives 8.7e-3 electron tracks in the gas per photon that crosses a chamber. Halo muons give 37
electrons per chamber per source muon, against 34 from a hand estimate.

## Response to particles in the beam

Primary electrons per chamber (mean of the four chambers) per source particle:

| T (MeV) | photon, capsule | photon, no target | neutron, capsule | neutron, no target |
|---|---|---|---|---|
| 0.1 | 0.21 | 0.011 | 0.12 | 0.0075 |
| 0.3 | 0.068 | 0.0044 | – | – |
| 1 | 0.90 | 0.26 | 0.20 | 0.016 |
| 3 | 2.4 | 0.14 | 0.20 | 0.0066 |
| 10 | 2.1 | 0.045 | 0.36 | 0.064 |
| 30 | 1.4 | 0.029 | 1.6 | 0.62 |
| 100 | 1.4 | 0.025 | 3.2 | 0.56 |
| 300 | – | – | 5.4 | 0.51 |
| 1000 | 1.9 | 0.012 | 11.2 | 1.1 |

With the capsule, 55–64 % of the charge comes from tracks born in the capsule. With no target, 65–75 % comes from
tracks born in the air. Electrons of 10 and 100 MeV in the beam give 8–12 electrons with the capsule, and muons of
1 and 10 GeV give 12. With no target all charged particles in the beam give about 2.3, from delta rays made in the
air.

## Response to a field outside the beam

Primary electrons per chamber per unit fluence (per particle/cm²):

| particle | halo (parallel to the beam) | isotropic |
|---|---|---|
| muon 0.3–10 GeV | 4.9–6.5e5 | – |
| proton, π⁻ at 1 GeV | 6.7e5, 6.1e5 | – |
| electron 10 / 100 MeV | 1.1e5 / 5.6e5 | – |
| photon 0.3 / 1 / 3 / 10 / 100 MeV | 1.4e3 / 3.3e3 / 7.9e3 / 2.2e4 / 1.1e5 | 2.9e3 / 6.8e3 / 1.4e4 / 3.1e4 / – |
| neutron 0.1 / 1 / 10 / 100 / 1000 MeV | – / 9.1e3 / 1.4e4 / 3.3e4 / 1.2e5 | 2.8e3 / 8.6e3 / 2.0e4 / 5.5e4 / – |

For photons and neutrons from outside the beam, 30–50 % of the charge comes from tracks born in the readout board.

## What distinguishes the candidates

- **Size of the deposits.** The Campbell quantity ⟨q²⟩/⟨q⟩ on a strip band is 150–450 electrons for photons and for
  charged particles in the beam. It is 2e3 to 2e4 electrons for neutrons, because recoils leave large charges. A
  halo of minimum-ionising particles gives about 120 on the bands across the track and about 2,000 on the bands
  along the track.
- **Time.** Photons and charged particles leave all their charge within 10 ns. Neutrons below 1 MeV leave 3–26 % of
  their charge at 10 µs to 1 ms, from capture photons. The simulation covers only the last 65 cm of flight, so the
  time of flight over 19.5 m must be added.
- **Scintillator against gas.** The ratio of the energy in a scintillator to the energy in the gas of the same arm
  is 2–20 for photons and electrons in the beam, 1–6 for muons in the beam, 100–1,000 for neutrons of 1–10 MeV, and
  300–3,000 (liquid) for any source outside the beam.
- **Chamber to chamber.** No difference outside the errors for no target, halo and isotropic sources. With the
  capsule, chamber B reads up to twice chamber D at high energy. The cause is the centroid of the beam-profile
  table, which is offset by 1–5 mm toward B. A centred beam gives four equal chambers.

## Fold with the neutrons in the beam

The evaluated Phase-4 EAR2 flux (`Final_evaluated_flux_Phase4_EAR2.root`, assumed to be per 7e12 protons) has
1.89e7 neutrons above 0.1 MeV, 9.0e6 above 1 MeV, 1.86e6 above 20 MeV and 6.2e5 above 100 MeV per pulse. Folded
with the response and scaled to a dedicated pulse of 8.5e12 protons (`results/neutron_fold.json`):

| | primary electrons per chamber per dedicated pulse |
|---|---|
| capsule in the beam | 1.0e7 (statistical error 1 %) |
| no target | 1.6e6 |

With the capsule, the shares by neutron energy are 19 % (0.1–1 MeV), 17 % (1–10 MeV), 33 % (10–100 MeV) and 31 %
(above 100 MeV).

**Comparison with the measurement.** The measured primary charge is about 3.5e7 electrons in chamber A per
dedicated pulse with the capsule (`../abs_gain/FINDINGS.md`), and about 2.3e7 with no target (ratio 1.54 from
`../charge_configs/FINDINGS.md`).

- The capsule adds 1.2e7 electrons in the data (with a wide error, 0.1e7 to 2e7). The neutrons in the beam that
  scatter in the capsule give 1.0e7 in the simulation. **The part of the flash that the capsule adds is explained
  by the fast neutrons in the beam.**
- The 2.3e7 electrons that are there with no target are not explained. Neutrons in the beam that interact in the
  air give 1.6e6, which is 14 times too few. This simulation has no beam pipe, no window, no collimator, no floor
  and no dump. The field these make is the subject of `../hall_g4/`.
- What the missing 2.3e7 electrons would need, from the field table above: about 400–1,000 neutrons of
  10–100 MeV per cm², or about 35 minimum-ionising particles per cm² parallel to the beam, or about 1e3–3e3
  photons of 1–10 MeV per cm².

Prompt photons in the beam with the capsule give at most 2 electrons per photon. The beam has about 0.5e6 to 2e6
prompt photons per pulse. They give about 1e6 electrons, which is at most 3 % of the flash.

## Assumptions and limits

- No hall, floor, dump, collimator, beam pipe or exit window. The world is air out to 1.1 m.
- With no target the air path matters. Starting the beam 105 cm below instead of 65 cm raises the response to 1 MeV
  photons by 26 % (with the capsule: 8.5 %). Where the real air path starts is not known.
- The analytic disk instead of the profile table changes the response by about 15 %.
- No quenching. The neutron responses below 3 MeV, where heavy recoils dominate, are upper limits.
- Gas gain and attachment are not modelled.
- Only neutrons are folded with a flux. The other species need a fluence from the hall model.

## The full chain: the hall model's particles started in the chamber model (added 2026-12-03, evening)

The hall model (`../hall_g4/`) writes every particle that enters a cylinder of radius 70 cm around the setup
(447k records: the field outside the beam and the beam itself). The generator `--flash-ps <file>` (commit
`6091846` on `gamma-flash`) starts each record in the chamber model at its entry point, with its direction, energy,
species, time and weight. Each record is used 40 times with a random rotation about the beam axis. Two
configurations were run, no target and capsule, in Ar/iC4H10 90/10. Scripts: `hall_ps_convert.py`, `hall_ps_run.py`,
`hall_ps_reduce.py`. Tables: `results/hall_ps_*.csv`, `results/hall_ps_summary.json`. The full account, with the
frame mapping and the caveats, is in `hall_ps_findings.txt`. Figures: `hall_ps_profiles_A.png`, `hall_ps_time.png`,
`hall_ps_entering.png`, `hall_ps_bands_A.png` in `$WORK_DATA/nTof_x17/gamma_flash/out/g4/`.

Primary electrons per chamber per dedicated pulse:

| | absolute (FLUKA files) | × 0.43 (measured neutron flux) | measured, chamber A |
|---|---|---|---|
| no target, mean of four | 1.62e7 ± 0.09e7 | 7.0e6 | 2.3e7 (1.5e7–3.4e7) |
| no target, chamber A | 1.64e7 | 7.0e6 | |
| capsule, mean of four | 4.20e7 ± 0.15e7 | 1.8e7 | 3.5e7 |
| capsule, chamber A | 3.85e7 | 1.7e7 | |
| capsule minus no target, chamber A | 2.2e7 | 0.95e7 | about 1.2e7 |

- **Beam against field** (mean of the four chambers). With no target, 75 % of the charge comes from the field
  outside the beam and 25 % from particles in the beam (79 % and 21 % in chamber A). With the capsule, 74 % comes
  from particles in the beam. The field outside the beam is the
  same with and without the capsule. 99 % of the charge enters through the bottom of the cylinder.
- **Entering species, no target.** Neutrons of 10–100 MeV give 5.1e6, protons of the field 4.6e6 ± 0.8e6, neutrons
  above 100 MeV 4.1e6 and photons 1.0e6.
- **What deposits the charge, no target.** Protons 51 %, electrons 31 %, light ions 11 %, heavier recoils 5 %. The
  tracks are born in the gas (38 %), in the air (18 %), in the readout board, frame and field cage (16 %); 19 % is
  the entering charged particle itself. Recoils are not quenched, so the ion parts are upper limits.
- **Time.** With no target, 72 % of the charge arrives at 50–200 ns after the first photons and 17 % before 50 ns.
  With the capsule, a second component at 1–3 µs carries 24 % of the charge. It comes from neutrons below 1 MeV in
  the beam that scatter in the capsule and make proton recoils in the isobutane.
- **Leading edge against the strip pulse (capsule).** In the simulation 6 % of the charge of the first 800 ns is
  deposited in the first 10 ns (photons in the beam on the capsule), 10 % in the first 30 ns, 20 % in the first
  50 ns and 50 % in the first 90 ns. The measured strip pulse reaches 2 % of its maximum 41 ns after its first
  charge, 10 % after 72 ns, 20 % after 91 ns and 50 % after about 125 ns (`../strip_waveform/results/timing_224709.json`).
  **The simulation has too much charge from the photons and the fastest neutrons, and its edge is about 40 ns
  early.**
- **Profile across chamber A, no target.** Along x the charge is flat within the errors. Along the height the
  charge falls by 12 ± 2 % per 10 cm; the top 10 cm get 0.62 times the charge of the bottom 10 cm. **The data are
  flat within 10 %.** The measured excess at one x edge is not reproduced.
- **Deposit size on a strip of the y view.** 4.4e3 ± 1.0e3 electrons with no target and 4.6e3 ± 1.6e3 with the
  capsule (measured: 2e3 to 9e3). The number of deposits per strip is 14–36 with the capsule at the lower
  normalisation and 33–85 at the absolute one (measured: about 43).
- **Chamber to chamber.** Equal within 5 % with no target. With the capsule C/A = 1.22 ± 0.09, which is probably
  statistical.

What this adds to the picture: the part that the capsule adds is reproduced with the lower normalisation. The
no-target level is 31–71 % of the measurement. The fall with height is the clearest disagreement with the data.
