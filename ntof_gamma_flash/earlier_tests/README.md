# earlier_tests — what the November 2025, February 2026 and May 2026 tests add to the γ-flash study

> **Corrected 2026-12-30 (round 8, role `nov25`).** The November ratios are now normalised with the proton log of n_TOF, which exists. Flash per proton: 5 cm / 20 cm is **1.22 ± 0.02** (not 1.40);
> relative to no target: ³He 1.61 ± 0.04, empty vessel with fibre 1.48 ± 0.04, lead 1.02 ± 0.03, gold 0.98 ± 0.03 (not 1.40, 0.90 and 0.91). In runs without beam-free triggers, the smallest real flashes had been
> subtracted as "no flash". The filled and the empty vessel are most likely different vessels. The numbers further down are the old ones. Details: `$WORK_DATA/ntof_pass2/holistic8/nov25/FINDINGS.txt`.

> **Correction, 2026-12-27.** One run of the Phase-4 FLUKA dump has 100 000 protons, not 50 000 (checked in n_TOF's own output files).
> Every number here "with the absolute normalisation of the FLUKA files" is therefore 2 times too high. The numbers scaled to the measured neutron
> flux (x 0.43) and all shapes and ratios are not affected. On the correct absolute scale the factor to the measured flux is 0.86.
> See `ntof_gamma_flash/README.md`.

Study of 2026-12-04/05. It extends the July–August γ-flash study of this directory's parent (`../README.md`). The
report is built by `make_report.py`. It goes to `$WORK_DATA/nTof_x17/gamma_flash/earlier/report/report.html`, with a copy
on EOS at `/eos/experiment/ntof/data/x17/july_beam/analysis/gamma_flash/earlier/`.

## The question

The July–August study concluded that the "γ-flash" charge in our chambers comes from fast neutrons of about 10 MeV to
a few hundred MeV. These neutrons knock protons and nuclear fragments out of material near the chambers. The photons
deposit less than 2 %. That study left four questions open:

- The simulation is short of the measured charge with no target in the beam, by a factor 1.4–3.
- The simulated charge falls with height, while the July chamber A was flat.
- The simulation puts 15 % of the charge in the first 40 ns, while the data have less than 2 %.
- The charge on the single digitised strip and the recovery time are not fully understood.

The three earlier test beams used configurations that July never had. They used drift gaps of 30, 16, 11 and 6 mm,
the drift field off, an aluminium and a carbon-fibre frame, six gases, and chambers at 5, 20 and 55 cm from the beam.
They also used several targets, and a strip read at 1 GS/s in a 6 mm gap. We use these data to test the fast-neutron
picture again and to attack the open questions. The dataset is final. Every answer comes from existing data and
simulation.

## The answer in short

1. **The arrival time of the charge is confirmed three times.** In the July 30 mm argon chamber the strip pulse reaches
   half height 110 ± 3 ns after the first charge. In the February 6 mm helium/ethane chamber, read by a different
   amplifier, the same delay is 100–129 ns (`strip_feb`). The February DREAM data of the same 6 mm chamber give
   half of the particles within 70–110 ns of the first and an arrival spread of 220–370 ns (10–90 %, `dream_lowhv`).
   Lowering the drift field by a factor 4 widens the pulse by only 40 ns, so the width is the arrival spread of the
   particles and not the drift time. A delay of 100 ns over the 19.5 m flight path is the arrival time of neutrons of
   about 50–130 MeV.
2. **The charge starts as ionisation in the drift gas.** With the drift voltage at 0 V, the May chamber keeps only
   0.3–0.5 of its charge. At high drift field the charge falls, as the mesh lets fewer drift electrons through
   (×0.54 from 1667 to 2500 V/cm in 6 mm He/Eth). Charge made inside the amplification gap, or pickup, would not
   depend on the drift field like this (`hv_current`).
3. **A target in the beam adds charge in proportion to how well it scatters fast neutrons, and the added charge
   arrives late.** In the February He/Eth chamber, relative to no target, the carbon capsule gives 2.7–4.4, B4C
   1.5–1.8 and a lead disc 1.12–1.17 (DREAM); the supply current gives 2.4, 1.8 and 1.3 in the same period. In
   November (Ar/CF4/iso), ³He in its Al vessel gives 1.61, the empty vessel 1.40, lead 0.90 and gold 0.91. A third to a
   half of the charge that carbon and B4C add arrives after 1.4 µs, which is the flight time of 1–2 MeV neutrons. A
   photon flash from the target could not arrive that late, and lead would add the most instead of the least.
4. **The flash is not a point source at the target, and with no target it hardly depends on the distance from the
   beam.** Moving the November boards from 20 cm to 5 cm from the beam pipe (no target) raises the charge by only
   1.40 ± 0.10. Moving the February chamber from 20 to 55 cm divides the charge by 2.3–3.1 with B4C in the beam and by
   1.6 with lead; the supply current gives 0.45 ± 0.22. A point source at the target would give a factor 6–8.
5. **Without a target, the charge falls with height, as the simulation predicts.** In February the no-target and lead
   profiles fall by 14 ± 2 % per 100 mm going up. With the carbon target the profile is flat, because the charge that
   the target adds rises with height (+13 to +15 % per 100 mm). The flat profile of July chamber A, which had the
   capsule in the beam, is therefore not in contradiction with the hall field. What the simulation lacks is a capsule
   component that rises with height and is large enough.
6. **The simulation (Geant4, with each earlier configuration built in) agrees with every measured ratio within its
   errors, except two.** The two exceptions are new:
   - **In helium the target matters more than the July rescaling of the simulation allows.** The July rescaling
     (beam part ×0.43, hall field ×2.0) reproduces the July argon numbers. It predicts capsule/no target = 1.7 in
     He/Eth; the data give 2.4–4.4. The simulation at its own FLUKA normalisation predicts 3.5, which fits helium but
     gives 2.8 against the measured 1.5 in argon. No single scaling of the two parts fits both gases.
   - **With the drift field off, the chamber keeps 0.3–0.5 of its charge; the simulation expects a few per cent** from
     the amplification gap and the first 0.5 mm of the 16 mm gap. Part of the drift gas must still be collected at 0 V (diffusion and the
     field that leaks from the amplification gap), but we have not shown this.
7. **Four interpretations written in the logbooks at the time do not hold.**
   - "Argon is sensitive to the flash through photon interactions": per MIP the gases are similar in the data, and the
     simulation makes He/Eth, not argon, the worst (1.6–2.0 times Ar/iso per MIP primary, from He recoils).
   - "The 2 mm Al plate changed nothing, so the flash is MeV photons": the supply current gives 0.59 ± 0.24 with the
     plate in front of Det-4 (no clean control), and the simulation predicts 0.63–0.83, since the plate stops MeV
     protons. The test cannot separate photons from neutrons.
   - "The carbon frame lowers the hits by 10–20 %": the current gives carbon/Al = 1.40 ± 0.45 and the simulation
     1.02–1.04. The frame makes 3.5–9 % of the charge in the simulation.
   - "Lead in the beam is indistinguishable from no target": lead adds 12–17 % in the February DREAM data.

## What each part measured

| part | dataset | main result | FINDINGS |
|---|---|---|---|
| `hv_current/` | resist-supply current of all Feb (2,178) and May (778) sub-runs, matched filter on the n_TOF bunch log | drift-field dependence; distance 0.45; absolute 1–3 nC per 10¹² p at each gas's efficiency onset (July A 16.7 at production); gain e-folding per gas; frame, gap and Al plate within the gain drift | [hv_current/FINDINGS.md](hv_current/FINDINGS.md) |
| `strip_feb/` | n_TOF digitiser, 1 GS/s, runs 223009/223011 (raw) and 223049 (histograms), 6 mm He/Eth | delay to half height 100–129 ns; about 5 independent deposits per dedicated pulse; dedicated/parasitic 2.2; an every-bunch component at most 5 %, which is pickup or charge at the readout plane | [strip_feb/FINDINGS.md](strip_feb/FINDINGS.md) |
| `dream_lowhv/` | February DREAM waveforms with the flash in the window, at unsaturated voltages, 15 He/Eth configurations | targets C 2.7–4.4 / B4C 1.5–1.8 / Pb 1.12–1.17; target-added charge late (1–2 MeV neutrons); profile falls 14 %/100 mm up without target, flat with carbon; distance 20→55 cm ÷2.3–3.1 (B4C), ÷1.6 (Pb); arrival spread 220–370 ns | [dream_lowhv/FINDINGS.md](dream_lowhv/FINDINGS.md) |
| `nov25/` | November–December 2025 DREAM runs (two 13 × 15 cm boards, Ar/CF4/iso), raw `.fdf` decoded | distance 20→5 cm ×1.40 ± 0.10 (no target); targets ³He/Al 1.61, empty vessel 1.40, Pb 0.90, Au 0.91, cap ≥ 2.05; most charge within 100–200 ns; SiPM recovery 8–10 ms; the 8 strips on the n_TOF DAQ (runs 222708–222715) show no flash | [nov25/FINDINGS.md](nov25/FINDINGS.md) |
| `g4_configs/` | Geant4 chamber model with the hall phase space, 52 configurations (local commit `aaf605a` on `gamma-flash` in `~/CLionProjects/MX17_Full_Geant_gflash`, not pushed) | charge ∝ gap (offset −0.8 mm); gas ratios; distance; frame 1.02–1.04; Al plate in front 0.63–0.83; targets | [g4_configs/FINDINGS.md](g4_configs/FINDINGS.md) |

## Measured against predicted

The simulation is given at its own FLUKA normalisation ("own") and with the July rescaling ("resc.", beam part
×0.43, hall field ×2.0). The data errors include the gain drift where it was measured.

| comparison | data | own | resc. | verdict |
|---|---|---|---|---|
| capsule / no target, argon (July 1.54; Nov ³He in Al 1.61) | 1.5–1.6 | 2.80 | 1.50 | needs the rescaling |
| capsule / no target, He/Eth (Feb) | 2.4–4.4 | 3.47 ± 0.32 | 1.69 ± 0.09 | fits own, not the rescaling |
| B4C / no target, He/Eth (Feb) | 1.5–1.8 | 1.8 (He) | 1.13 (Ar) | fits own |
| Pb / no target (Feb He; Nov Ar) | 1.12–1.34; 0.90 | 1.29 (Ar) | 1.08 (Ar) | resc. closer |
| no target, 5 cm / 20 cm, Ar/CF4/iso (Nov) | 1.40 ± 0.10 | 1.77 ± 0.19 | 1.29 ± 0.19 | both within 2σ, resc. closer |
| B4C, 55 cm / 20 cm, He/Eth 6 mm (Feb) | 0.32–0.43 (DREAM), 0.45 ± 0.3 (current, Ar/CO2) | 0.40 ± 0.07 | 0.60 ± 0.07 | fits own |
| Pb, 55 cm / 20 cm, He/Eth 6 mm (Feb) | 0.63 | 0.49 ± 0.05 | 0.65 ± 0.07 | fits resc. |
| carbon-fibre frame / Al frame | 1.40 ± 0.45 | 1.02–1.04 | 1.03–1.06 | consistent |
| 2 mm Al in front of the chamber (May Det-4) | 0.59 ± 0.24, no control | 0.63–0.71 | 0.78–0.83 | consistent |
| drift 0 V / drift on (May Det-3, Ne/iso 16 mm) | 0.30 (0.21–0.42); raw 0.49 | ≲ 0.03–0.10 | — | **disagrees** |
| gap 11 mm / 6 mm (He/Eth, same day) | 1.10 ± 0.55 | 1.7–2.0 | — | not decisive |
| half-height delay of the charge (6 mm He/Eth) | 100–129 ns | 85 ns (July model) | — | data later, as in July |
| target-added charge after 1 µs | ⅓–½ of the added charge (C, B4C) | late/early ratio ×9–15 above no target | — | consistent |

**Reading the table.** The cases dominated by charge that the target sends out (B4C and carbon in helium, B4C at
55 cm) follow the simulation at its own normalisation. The cases dominated by the field in the hall (no target, lead,
the November distance) follow the rescaled version. A single scale factor per component cannot do both. Three
possibilities remain, and these data cannot separate them. Helium may respond more to the 1–10 MeV neutrons that the
target scatters than the model says (He elastic scattering and the ethane protons). The July setup may have carried
more nearby material than the February single chamber, which adds hall-like charge in July only. Or the hall field in
the model may have the wrong energy spectrum.

## What this does not establish

- **The absolute charge of the earlier chambers is not comparable with July.** The supply current gives 1–3 nC per
  10¹² protons at each gas's efficiency onset. This is 6–50 times below July chamber A at its production voltage. The
  factor mixes chamber, gas, gain and how far above its onset each chamber ran. We have no absolute gain for the
  earlier chambers.
- **Gain drift dominates many comparisons.** There is no pressure or temperature record. The controls give 20 %
  (argon mixtures) to 40 % (He/Eth) between configurations measured at different times. The gas was often still
  flushing after a change. The frame, gap and Al-plate comparisons are within this systematic.
- **The first 40 ns are still not resolved.** In the 6 mm strip, fully prompt deposition would put only 1–3 % of the
  charge in the first 40 ns, because of the 350 ns drift time. The DREAM shaper (76–180 ns) cannot resolve it either.
  So the 15 % of the simulation against < 2 % of the July data stays open.
- **No absolute timing against the photons in February.** The photon arrival in the DREAM window is not known, and
  the two digitised strips differ by 57 ns. All delays are measured from the first charge in each channel.
- **The November ratios have no beam-intensity normalisation** (no bunch log for those dates). Pb and Au at 0.90 are
  within the run-to-run spread of 1–14 %.
- **Target geometry is not recorded.** The masses and heights of the February targets, and the beam-pipe radius in
  November, are assumed in the simulation.
- **The drift-off disagreement is not explained.** It rests on one May chamber with a floating mesh and an injection
  circuit; the February 0 V run (run_71, Ar/CO2) was not measurable.

## Directory map

- `BRIEF_COMMON.txt`: the brief given to the five parts (data locations, rules).
- `hv_current/`, `strip_feb/`, `dream_lowhv/`, `nov25/`, `g4_configs/`: code, `results/` tables and `FINDINGS.md`.
- `make_report.py`: builds the HTML report.
- Data, caches and figures: `$WORK_DATA/nTof_x17/gamma_flash/earlier/<part>/` (ucla disk, not a durable copy; every
  part re-fetches from EOS). Logbook text extracted from the docx/pdf originals: `$WORK_DATA/nTof_x17/gamma_flash/earlier/logbooks/`.
- Logbook corrections found along the way (gas, gap, frame, distance, targets per run) are in
  `hv_current/results/run_configuration_table.csv` and in each FINDINGS.
