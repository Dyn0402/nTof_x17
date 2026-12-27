# How the simulated flash charge changes with the configurations of the earlier tests (Geant4)

> **Correction, 2026-12-27.** One run of the Phase-4 FLUKA dump has 100 000 protons, not 50 000 (checked in n_TOF's own output files).
> Every number here "with the absolute normalisation of the FLUKA files" is therefore 2 times too high. The numbers scaled to the measured neutron
> flux (x 0.43) and all shapes and ratios are not affected. On the correct absolute scale the factor to the measured flux is 0.86.
> See `ntof_gamma_flash/README.md`.

Date: 2026-12-05. Code and tables: this directory (`configs.py`, `run_configs.py`, `reduce_config.py`,
`analyze.py`, `mip.py`; tables in `results/`). Figures and reduced runs:
`$WORK_DATA/nTof_x17/gamma_flash/earlier/g4_configs/` (133 MB). Simulation: worktree
`~/CLionProjects/MX17_Full_Geant_gflash`, branch `gamma-flash`, new local commit `aaf605a` on top of `6091846`
(not pushed, not merged), built in `build-cfg/`.

## The answer in short

All numbers are primary electrons in the drift gas of one chamber per dedicated pulse, as ratios to a reference
configuration. The reference is the July setup: 30 mm gap, Ar/iC4H10 90/10, the 3He capsule in the beam, chamber
front 20.45 cm from the beam axis.

- **Drift gap.** The flash charge is proportional to the active gap, with a small offset of about −0.8 mm.
  With the readout plane fixed and a drop-in cathode, 6 mm gives 0.17–0.20 of the 30 mm charge (Ar), 11 mm gives
  0.33–0.34 and 16 mm gives 0.49–0.52. In He/Eth the 6 mm value is 0.13–0.17. The 150 µm amplification gap holds
  0.3–0.4 % of the 30 mm charge, and the amplification gap plus the first 0.5 mm hold 1.8 %.
- **Gas.** Relative to Ar/iC4H10 90/10, the flash charge is 0.15–0.18 in He/Eth, 0.5 in Ne/iso, 0.72–0.87 in
  Ar/CO2, 0.76–0.95 in Ar/CF4, 0.85–0.99 in Ar/CF4/iso and 1.08–1.30 in Ar/CF4/CO2. The first number of each range
  is with the capsule and the second is with no target. **Per MIP primary, He/Eth is the worst gas, not the best:
  the flash is 1.6–2.0 times larger compared to a MIP than in Ar/iso**, because neutrons give large He recoils.
  Per MIP primary, the argon mixtures with little or no isobutane are 3–25 % better than Ar/iso, and Ne/iso is
  5–14 % worse.
- **Distance from the beam axis.** Going from 20 cm to 5 cm multiplies the charge by 3.4 with the capsule and by
  1.6–1.8 with no target. Going from 20 to 55 cm multiplies it by 0.32 with the capsule, 0.65 with no target, and
  0.4–0.5 with a thin B4C or Pb disc. The field from the hall is nearly the same at all three distances. The
  part made by the beam and the target falls steeply.
- **Frame.** Replacing the aluminium frame by carbon fibre changes the charge by +2 to +4 % (±2–3 %). The frame
  and its neighbours (gas frame, window flange, field cage, support plate) are the birth place of 3.5 % of the
  charge with the capsule and 9 % with no target. The model gives no reduction.
- **2 mm Al plate.** In front of the chamber, the plate lowers the charge to 0.63–0.71 (the prompt part to
  0.59–0.71; 0.78–0.83 in the rescaled variant). Behind the chamber, it changes nothing (0.97–0.98 ± 0.05). The plate in front stops the protons and
  electrons that the beam and the target send toward the chamber.
- **Targets** (Ar/iso, relative to no target): the 3He capsule 2.8, the empty capsule 2.7, a 2.5 mm B4C disc
  1.5, a 1 mm Pb disc 1.3. The 3He fill adds only 3 ± 3 %. In He/Eth the empty capsule gives 3.5 and B4C 1.8.
- These ratios come from the hall model at its own (FLUKA) normalisation. That model is short of the measured
  no-target charge and too high on capsule / no target (2.8 against the measured 1.54). A rescaled variant
  (particles in the beam × 0.43, hall field × 2.0) reproduces both July numbers in chamber A (3.3e7 and 2.3e7,
  measured 3.5e7 and 2.3e7). Every ratio that mixes beam and field is given in both versions below. In the
  rescaled variant the target and distance effects are much smaller: the excess over no target shrinks to about a
  third (capsule 1.50, B4C 1.13, Pb 1.08), and the 5 cm / 20 cm ratio is 2.1 with the capsule.

## What was simulated

The input is the hall model's station phase space (`../../hall_g4/`, `station_phase_space_ours_shielding.npy`,
447,081 records). It holds the particles in the beam and the prompt field around the setup, per pulse of 8.5e12
protons. Each record is started in the chamber model on the surface of the 70 cm station cylinder, exactly as in
`../../g4/hall_ps_findings.txt`. Each record is used 40 or 160 times with a random azimuth.

New options in the simulation (commit `aaf605a`, all at run time):

- `--arms A` builds only chamber A; `--mm-only` leaves out the SiPM wall, the plastics and the liquids.
- `--dropin G` places a drop-in cathode (5 µm Cu + 50 µm mylar + 5 µm Cu) inside the 30 mm drift volume, G mm from
  the mesh. The readout plane does not move. This is what the Feb drop-in drift window and the May adjustable window
  did. The gas behind the drop-in cathode still exists and still makes recoils, but its charge is not counted.
- `--frame-mat CFRP` makes the 30 mm gas frame carbon fibre (1.55 g/cm³, 2 % H); `--frame-mat-all` also the
  window flange and the 8 mm support plate.
- `--capsule-fill Air` empties the capsule (the "carbon target" of Feb and May is the same Al vessel in CFRP with
  no 3He).
- `--front-plate Al:2` / `--back-plate Al:2`: a 400 × 400 × 2 mm plate 5 mm in front of the window or 5 mm behind
  the support plate.
- `--slab Pb:1` and `--slab B4C:2.5` (existing option, Pb added): a disc of radius 50 mm at the capsule position.
- The scorer now splits the drift charge by distance from the mesh (edges 0.5, 1, 2, 3.6, 6, 11, 16, 20, 25 mm) and
  by time (before and after 1 µs). Therefore one 30 mm run gives every gap, and the amplification gap is scored
  separately.

Two geometries were used. "J" is the July setup with four chambers and the full stack; its numbers are the mean of
the four chambers. "E" is one chamber at the place of chamber A with the Micromegas module only. This is closer to
Feb (one chamber) and May (two chambers at 90°). The two geometries agree for chamber A within 5 %: E / J =
0.95 ± 0.02 (capsule) and 0.94 ± 0.02 (no target) with paired runs.

52 configurations were run (`configs.py`), 17 of them again with 160 uses per record. About 46 core-hours on the
desktop. Primary electrons are E_dep / W with the W of each gas mixture (`GasProperties`, Garfield++ ICRU values,
linear in the mole fraction): Ar/iso 26.1 eV, He/Eth 40.7, Ar/CO2 28.4, Ar/CF4 27.2, Ar/CF4/iso 27.1,
Ar/CF4/CO2 30.6, Ne/iso 34.8. The run with 40 uses and the run with 160 uses of the same configuration are
independent samples; they agree within their errors for all 17 configurations (`results/check_L40_vs_L160.csv`).

How the errors are made. Every configuration transports the same hall records. A ratio X/Y is therefore computed
record by record: the error is sqrt(Σ_r (x_r − R y_r)²) / Y. This keeps the correlation between the two
configurations, so a ratio is much better known than either absolute value. The errors are statistical only.

## 1. Drift gap

The drift charge was scored in slices of distance from the mesh. The ratio Q(G) / Q(30 mm) is shown in
`gap_scan.png`, for a cut on the depth inside the 30 mm run and for the drop-in cathode runs.

| configuration | 6 mm | 11 mm | 16 mm | prompt (< 1 µs), 6 mm |
|---|---|---|---|---|
| Ar/iso, capsule, depth cut | 0.179 ± 0.009 | 0.342 ± 0.013 | 0.520 ± 0.014 | 0.188 ± 0.005 |
| Ar/iso, capsule, drop-in cathode | 0.170 ± 0.009 | 0.328 ± 0.015 | 0.489 ± 0.022 | 0.195 ± 0.008 |
| Ar/iso, no target, depth cut | 0.180 ± 0.006 | 0.342 ± 0.011 | 0.513 ± 0.015 | 0.187 ± 0.005 |
| Ar/iso, no target, drop-in | 0.202 ± 0.017 | – | – | 0.199 ± 0.013 |
| He/Eth, empty capsule, depth cut (Feb) | 0.171 ± 0.016 | 0.356 ± 0.027 | 0.529 ± 0.034 | 0.207 ± 0.013 |
| He/Eth, empty capsule, drop-in (Feb) | 0.133 ± 0.022 | 0.295 ± 0.043 | 0.426 ± 0.052 | 0.150 ± 0.011 |
| Ar/CO2, B4C, depth cut (Feb) | 0.181 ± 0.013 | 0.332 ± 0.016 | 0.488 ± 0.018 | 0.192 ± 0.013 |
| Ar/CO2, B4C, drop-in (Feb) | 0.179 ± 0.015 | – | – | 0.182 ± 0.015 |
| proportional to the gap | 0.200 | 0.367 | 0.533 | |

- The charge is proportional to the gap with a small offset. A straight line through the depth cuts from 3.6 to
  30 mm gives Q(G) ∝ G − 0.7 to G − 0.8 mm (Ar), and G − 0.8 mm in He/Eth. The reason is that the charge per mm is
  10–15 % lower within 4 mm of the mesh than in the middle of the gap (`depth_profile.png`). We have not traced the
  cause in the model.
- The drop-in cathode gives the same charge as the depth cut within 1–1.5 σ. The gas behind the drop-in cathode
  carries the rest: active plus dead gas is 0.98–1.00 of the 30 mm charge. Therefore the drop-in foil itself adds
  nothing measurable.
- **Reduction 30 → 6 mm: a factor 5–6 in Ar** (1/0.17–1/0.20) **and 6–7.5 in He/Eth.** The Feb status report
  saw the hit rate fall by a factor 4–5; hits are not charge.
- In the rescaled variant (beam × 0.43, field × 2.0) the ratios are 0.01–0.04 higher (`gap_scan_rescaled.csv`).
- **Amplification gap and the drift-field-off measurement.** The model's amplification gap is 150 µm (real 128
  µm). It holds 0.31 ± 0.01 % of the 30 mm charge with the capsule, 0.38 ± 0.02 % with no target, 0.40 ± 0.04 % in
  Ar/CO2 with B4C, and 0.7 ± 0.5 % in He/Eth. Scaled to 128 µm this is 0.26–0.34 % in Ar. Per mm the
  amplification gap holds 0.6–0.8 of the drift density (a MIP gives 0.86 in the same geometry). The first 0.5 mm
  above the mesh hold 1.4–1.5 %. With the drift field off, the collected charge should therefore lie between the
  amplification gap alone and the amplification gap plus the first ~0.5 mm. **Compared with the drift-field-on
  charge of a 6 mm gap, this is 2 % (amplification gap only) to 10 % (plus 0.5 mm)** in Ar/iso and Ar/CO2. The
  real collection depth with no drift field (field leakage through the mesh, diffusion) is not modelled.

## 2. Gas

All gases in the July geometry, with the capsule and with no target (`gas.png`, `results/gas.csv`).
"Flash/MIP" is the flash charge divided by the primaries of a 1 GeV muon crossing the 30 mm gap perpendicularly
in the same gas (`mip.py`, mean of 4,000 muons), relative to the same quantity in Ar/iso. The gain needed for MIP
efficiency scales roughly as 1 / (MIP primaries), so flash/MIP measures the avalanche charge of the flash at the
voltage where the chamber becomes efficient.

| gas | MIP primaries, 30 mm (mean / median) | flash / Ar-iso, capsule | prompt | flash / Ar-iso, no target | flash/MIP rel. Ar-iso, capsule | no target |
|---|---|---|---|---|---|---|
| Ar/iC4H10 90/10 | 293 / 221 | 1 | 1 | 1 | 1 | 1 |
| He/C2H6 96.5/3.5 | 27 / 19 | 0.181 ± 0.011 | 0.146 ± 0.006 | 0.147 ± 0.010 | **1.98 ± 0.12** | **1.61 ± 0.11** |
| Ar/CO2 70/30 | 269 / 201 | 0.724 ± 0.026 | 0.884 ± 0.016 | 0.869 ± 0.022 | 0.79 ± 0.03 | 0.94 ± 0.02 |
| Ar/CF4 90/10 | 298 / 221 | 0.758 ± 0.024 | 0.953 ± 0.013 | 0.948 ± 0.026 | 0.75 ± 0.02 | 0.93 ± 0.03 |
| Ar/CF4/iC4H10 88/10/2 | 299 / 227 | 0.851 ± 0.027 | 0.991 ± 0.013 | 0.993 ± 0.028 | 0.83 ± 0.03 | 0.97 ± 0.03 |
| Ar/CF4/CO2 45/40/15 | 384 / 289 | 1.080 ± 0.036 | 1.284 ± 0.021 | 1.300 ± 0.044 | 0.82 ± 0.03 | 0.99 ± 0.03 |
| Ne/iC4H10 95/5 | 133 / 96 | 0.475 ± 0.014 | 0.505 ± 0.011 | 0.516 ± 0.021 | 1.05 ± 0.03 | 1.14 ± 0.05 |

Rescaled variant (beam × 0.43, field × 2.0), flash / Ar-iso with the capsule: He/Eth 0.160, Ar/CO2 0.80, Ar/CF4
0.87, Ar/CF4/iso 0.94, Ar/CF4/CO2 1.22, Ne/iso 0.51; flash/MIP relative to Ar/iso: He/Eth 1.75, Ar/CO2 0.87,
Ar/CF4 0.85, Ar/CF4/iso 0.92, Ar/CF4/CO2 0.93, Ne/iso 1.12 (`results/gas_rescaled.csv`).

What the table means.

- **Within the argon mixtures, the flash follows the MIP charge, except for hydrogen.** Isobutane carries the
  hydrogen. Slow neutrons (keV to 1 MeV) that scatter in the capsule make proton recoils on that hydrogen 1–3 µs
  later. This is the late component of the capsule runs. Without isobutane (Ar/CO2, Ar/CF4) that component
  disappears: the total falls to 0.72–0.76, while the prompt charge only falls to 0.88–0.95.
- **He/Eth.** The flash in He/Eth is 0.15–0.18 of Ar/iso, but a MIP leaves only 0.091 of the Ar/iso primaries. In
  He/Eth, 31–42 % of the flash charge is deposited by He recoils (Geant4 "alpha"), from elastic scattering of
  neutrons on 4He. A recoil takes up to 64 % of the neutron energy, so each one is a large deposit. Therefore, at
  equal MIP efficiency, the flash in He/Eth is 1.6–2.0 times larger than in Ar/iso (1.5–1.8 rescaled, 1.5–1.6 for
  the prompt part). This is the opposite of the logbook impression that helium is "less flash-sensitive". Any
  advantage of He/Eth must come from the gain curve or the discharge behaviour, not from the primary charge.
- Ne/iso is 5–14 % worse than Ar/iso per MIP primary. Heavy recoils (mostly Ne) carry 8–11 % of its flash charge
  and alphas 3–7 %.
- Ar/CF4/CO2 has the most primaries of all, both for the flash and for a MIP. Per MIP primary it is 1–18 % better
  than Ar/iso.

**Quenching.** Geant4 counts the full deposited energy of a nuclear recoil; the model has no quenching. We bound it
with a factor per depositing species: protons 0.95–1.0, d/t/3He 0.93–1.0, alphas 0.85–1.0, heavier recoils 0.3–0.7
(Lindhard, keV–MeV), and deposits made at a neutron step (sub-threshold recoils) 0.2–1.0. With the central values
(0.98, 0.97, 0.95, 0.5, 0.4) the total charge falls by 5–9 % in every gas (factor 0.91–0.96). The gas ratios move
by at most 7 % within the bounds: He/Eth / Ar-iso is 0.170–0.194 with the capsule and 0.142–0.155 with no target.
He recoils at MeV are alpha particles in helium, whose W is only 3 % above the electron W, so the He/Eth result
does not depend on quenching. Penning transfer (He/ethane, Ne/iso, Ar/iso) lowers W for all particles alike, so it
cancels in flash/MIP but changes the absolute primaries by up to ~10–30 %.

## 3. Distance from the beam axis

One chamber (geometry E), front face at 5, 20.45 and 55 cm (`distance.png`, `results/distance.csv`). In Nov 2025
the chambers went from about 20 to about 5 cm (no target, Ar/CF4/iso); in Feb from 20 to 55 cm (He/Eth, 6 mm,
carbon frame, Pb and B4C discs).

| configuration | 5 cm / 20 cm | 55 cm / 20 cm | 5 cm, rescaled | 55 cm, rescaled |
|---|---|---|---|---|
| Ar/iso, capsule | 3.37 ± 0.19 | 0.32 ± 0.03 | 2.14 ± 0.16 | 0.55 ± 0.06 |
| Ar/iso, no target | 1.58 ± 0.15 | 0.65 ± 0.07 | 1.13 ± 0.15 | 0.74 ± 0.09 |
| Ar/CF4/iso, no target (Nov) | 1.77 ± 0.19 | – | 1.29 ± 0.19 | – |
| He/Eth, B4C 2.5 mm, 6 mm, CFRP frame (Feb) | – | 0.40 ± 0.07 | – | 0.60 ± 0.07 |
| He/Eth, Pb 1 mm, 6 mm, CFRP frame (Feb) | – | 0.49 ± 0.05 | – | 0.65 ± 0.07 |

- The part made by particles in the beam (the in-beam records and everything they make in the target and the air)
  falls steeply: ×3.4–4.3 at 5 cm and ×0.14–0.28 at 55 cm.
- The part made by the hall field is flat within its errors: 0.97 ± 0.15 at 5 cm and 0.77 ± 0.10 at 55 cm. This
  agrees with the hall model's fluence, which is roughly flat in radius from 5 to 50 cm.
- Therefore the distance dependence measures the mix of beam and field. With no target, 25 % of the charge at
  20 cm comes from the beam in the FLUKA normalisation, and 7 % in the rescaled variant.
- The prompt (< 1 µs) charge with the capsule falls less at 55 cm (0.39) than the total (0.32), because the slow
  1–3 µs recoils come from the capsule.

## 4. Frame: aluminium against carbon fibre

| comparison | ratio | prompt |
|---|---|---|
| CFRP gas frame / Al, capsule (July geometry) | 1.03 ± 0.02 | 1.01 ± 0.02 |
| CFRP gas frame + flange + support plate / Al, capsule | 1.04 ± 0.02 | 1.03 ± 0.02 |
| CFRP gas frame / Al, no target | 1.02 ± 0.03 | 1.03 ± 0.03 |
| CFRP / Al, He/Eth, empty capsule, 6 mm (Feb) | 1.02 ± 0.03 | 1.06 ± 0.03 |

- Where the charge is born (`summary.json`, `origin_share`): the gas frame 1.2 % (capsule) and 3.3 % (no target);
  the window flange, field cage and support plate together another 2.3 % and 5 %. So frame-like structure makes at
  most 3.5–9 % of the charge, mostly as protons.
- Carbon fibre has 2 % hydrogen. Fast neutrons therefore make about as many protons in it as in aluminium. The
  model predicts no reduction, and if anything an increase of 2–4 % (1–2 σ).
- The Feb logbook reports 10–20 % fewer hits with the carbon frame. The model does not reproduce this. If that
  reduction is real, it comes from another change made at the same time (the logbook lists the nBLMs, grounding
  and noise changes, and a move from 55 to 20 cm), not from the frame material.

## 5. 2 mm aluminium plate (May)

The May status document says both "in front of" and "behind" Det-4; the logbook says "on detector 4". Both were
simulated (one chamber, 30 mm).

| comparison | total | prompt | beam part | hall-field part | total, rescaled |
|---|---|---|---|---|---|
| plate in front, capsule, Ar/iso | 0.69 ± 0.04 | 0.59 ± 0.02 | 0.61 ± 0.05 | 0.88 ± 0.06 | 0.78 ± 0.04 |
| plate in front, no target, Ar/iso | 0.71 ± 0.04 | 0.71 ± 0.04 | 0.20 ± 0.02 | 0.88 ± 0.06 | 0.83 ± 0.06 |
| plate in front, B4C, Ar/CF4 (May) | 0.63 ± 0.03 | 0.64 ± 0.03 | 0.32 ± 0.03 | 0.86 ± 0.06 | 0.79 ± 0.05 |
| plate behind, capsule, Ar/iso | 0.97 ± 0.05 | 0.99 ± 0.04 | 1.00 ± 0.07 | 0.91 ± 0.06 | 0.94 ± 0.05 |
| plate behind, B4C, Ar/CF4 (May) | 0.98 ± 0.05 | 0.99 ± 0.05 | 1.01 ± 0.06 | 0.96 ± 0.07 | 0.97 ± 0.07 |

- A plate in front lowers the charge by 17–37 %. It stops the secondaries that the beam makes in the air and the
  target and sends sideways toward the chamber: protons below about 20 MeV and electrons below about 1 MeV. These
  are MeV particles, not X-rays.
- A plate behind the chamber changes nothing.
- The logbook conclusion ("no difference, so the flash is high-energy particles, not X-rays") does not follow in
  either case. With the plate behind, no change is expected for any flash source. With the plate in front, the
  model expects a 17–37 % drop, which a short DREAM saturation test may not resolve.

## 6. Targets

| comparison (Ar/iso, July geometry) | total | prompt | rescaled total | rescaled prompt |
|---|---|---|---|---|
| 3He capsule / no target | 2.80 ± 0.13 | 2.09 ± 0.07 | 1.50 ± 0.04 | 1.29 ± 0.02 |
| empty capsule / no target | 2.72 ± 0.14 | 2.03 ± 0.06 | 1.48 ± 0.04 | 1.28 ± 0.02 |
| B4C 2.5 mm disc / no target | 1.48 ± 0.06 | 1.24 ± 0.02 | 1.13 ± 0.02 | 1.07 ± 0.01 |
| Pb 1 mm disc / no target | 1.29 ± 0.02 | 1.23 ± 0.02 | 1.08 ± 0.01 | 1.06 ± 0.01 |
| empty capsule / 3He capsule | 0.97 ± 0.03 | | 0.99 ± 0.02 | |

| comparison (He/Eth, one chamber) | total | rescaled |
|---|---|---|
| empty capsule / no target, 30 mm | 3.47 ± 0.32 | 1.69 ± 0.09 |
| B4C / no target, 30 mm | 1.76 ± 0.14 | 1.21 ± 0.04 |
| Pb 1 mm / B4C, 6 mm, CFRP frame | 0.72 ± 0.11 | 0.89 ± 0.05 |
| B4C / empty capsule, 6 mm, CFRP frame | 0.63 ± 0.13 | 0.82 ± 0.08 |

- The capsule effect comes from the Al vessel and the CFRP wrap, not from the 3He. The 500 bar 3He adds 3 ± 3 %.
  Along the beam the vessel is a long piece of aluminium (the beam runs along its 8.6 cm axis).
- B4C adds mostly late charge: after 1 µs, B4C / no target is 5.5 ± 2.2 (rescaled 3.7 ± 0.9), against 1.24 for
  the prompt charge. The slow neutrons it scatters make recoils in the gas. In He/Eth these are He recoils, so the
  late excess with B4C and the capsule is larger in He/Eth than in Ar.
- The measured July capsule / no target is 1.54 (HV current). The FLUKA-normalised model gives 2.8, the rescaled
  variant 1.50. This is the July disagreement in the no-target level, not a new one.
- The Pb and B4C disc dimensions are not in the records. We assumed radius 50 mm and Pb 1 mm thick. For a thin disc,
  the excess over no target (ratio − 1) scales roughly with the thickness.

## Absolute numbers

`results/absolute.csv` (FLUKA normalisation, and × 0.43) and `results/absolute_rescaled.csv`. For example, per
chamber and dedicated pulse, FLUKA normalisation: reference 4.2e7 (rescaled 3.5e7); no target 1.5e7 (2.3e7);
He/Eth with the capsule 7.6e6; one chamber at 5 cm with the capsule 1.3e8; Feb He/Eth, empty capsule, 6 mm drop-in
9.2e5 (active gap only). The column `Q_active` is the charge in the active gap; `Q` is the whole 30 mm volume,
including the gas behind a drop-in cathode.

## What this does not establish, and what the model cannot do

- **The hall field is the July one.** It is the hall model with the pipe configuration "ours" (pipe ending at
  19.0 m). The earlier tests had other pipe ends, a plastic cap on the beam pipe in some Feb runs, a PE+Pb
  shielding stack (Feb 6), nBLM detectors and a Timepix holder. None of these are modelled.
- **The beam / field mix is uncertain by a factor of about 2.** The FLUKA-normalised model is short of the
  measured no-target charge. Every ratio that mixes the two parts (targets, distance, the Al plate in front) is
  therefore given in two versions, and the truth is not known to lie between them.
- **Only primary ionisation.** There is no gain, attachment, Penning transfer, space charge, resistive-layer
  charging or DREAM response. The HV current measures gain × primaries; a turn-off voltage in DREAM depends on the
  gain curve of each gas. These predictions must be combined with a gain curve before they are compared with a
  turn-off voltage.
- **Quenching** is bounded, not modelled. It changes totals by 5–9 % and gas ratios by at most 7 %.
- **Geometry not available:** the Nov 2025 "plein" and "strip" chambers (we used the MX17 module); the Nov 2 bar
  3He tube, the gold target and the Timepix target (unknown dimensions; not simulated); the frame and feet of
  the drop-in window; the second May chamber at 90° and the SiPM wall behind Det-3; the real dimensions of the Pb
  and B4C discs.
- **The real collection depth with the drift field off** is not modelled. We give the bracket 2–10 % of the 6 mm
  charge.
- **The lower charge density near the mesh** (−10 to −15 % within 4 mm) is a model result that we have not
  explained. It sets the −0.8 mm offset of the gap law.
- **Statistics.** Ratios of the hall-field part carry 6–18 % errors, because only ~1,800–6,800 hall records reach
  one chamber. In He/Eth with one chamber, ratios that involve the late charge carry 10–40 % errors.
- **The July open questions carry over unchanged:** the simulated charge falls with height while the data are
  flat; the simulation has too much charge in the first 40 ns. The prompt / total split given here inherits that.

## Tables

- `results/predictions.csv`, `results/predictions_rescaled.csv`: every comparison (block, label, ratio, error,
  absolute charges), including all depth cuts.
- `results/gap_scan*.csv`, `results/gas*.csv`, `results/distance*.csv`: the tables above in full.
- `results/absolute*.csv`: per configuration the charge, beam and field parts, prompt part, amplification gap,
  first 0.5 mm, quenched charge (central, low, high), shares by depositing species and by entering species.
- `results/species_by_origin_J_ref.csv`, `_J_none.csv`: depositing species × birth location.
- `results/mip_primaries.csv`: MIP primaries per gas for 0.5, 6, 11, 16, 30 mm (mean, median, 70 % truncated mean).
- `results/check_L40_vs_L160.csv`: two independent samples of the 17 configurations run twice.
- `results/summary.json`: gap-law fits and the shares by birth location.

## Figures

All in `$WORK_DATA/nTof_x17/gamma_flash/earlier/g4_configs/figures/` (the `_rescaled` versions use beam × 0.43,
field × 2.0):

- `gap_scan.png`: flash charge against active gap, relative to 30 mm, for the depth cut and the drop-in cathode.
- `depth_profile.png`: charge per mm against distance from the mesh, relative to the mean beyond 2 mm.
- `gas.png`: flash charge per gas relative to Ar/iso (bars) and flash / MIP primaries (black marks).
- `distance.png`: flash charge against the distance from the beam axis, relative to 20 cm, with the hall-field
  part dashed.

## Scripts

- `configs.py`: the 52 configurations and their simulation options.
- `run_configs.py`: runs them (10 record chunks each, same seed per chunk), reduces each one when it finishes and
  deletes the ROOT files.
- `reduce_config.py`: ROOT → per-record parquet (charge by arm, depth bin, time; species × birth location × depth
  class).
- `analyze.py` (`--rescaled` for the rescaled variant): every ratio, table and figure.
- `mip.py`: MIP primaries per gas.
- Simulation changes: `MX17_Full_Geant_gflash` commit `aaf605a` (SimConfig, mx17_full_sim.cc, DetectorConstruction,
  FlashScorer). Local only.
