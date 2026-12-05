# The γ flash on DREAM at low resist voltage, February 2026 (dream_lowhv)

## The answer in short

In February 2026 the DREAM window opened about 0.5 µs before the flash, and the resist-voltage scans went low enough
that DREAM did not saturate. We used 15 configurations of the He/C2H6 96.5/3.5 runs (gap 6, 11 and 30 mm, target
none, lead, B4C, carbon, chamber 20 or 55 cm from the target) to measure the flash charge across the chamber and its
time structure.

1. **The target sets the flash charge, and lead adds almost nothing.** At the same voltage and per proton, the flash
   charge with the carbon target is 2.7 to 4.4 times the charge with no target. With the B4C disc it is 1.7 to 1.8
   times, and with the lead disc 1.12 to 1.17 times. The same ordering appears in two periods two weeks apart (30 mm,
   4-6 Feb, and 6 mm, 21 Feb-1 Mar).
2. **The charge that a target adds arrives later than the no-target flash.** Without a target (or with lead) the flash
   current is a single peak. The carbon and B4C targets add the same prompt peak and, in addition, a second component
   at about 1.7 µs in the window, roughly 1.0-1.2 µs after the flash onset (allowing for half the drift time). A neutron
   of about 1.3-2 MeV needs that long, beyond the photons' 65 ns, to fly the 19.5 m from the spallation target. A third to a half of the target-added charge comes after 1.4 µs, against
   a tenth for the no-target flash. Prompt photons from the target cannot arrive that late.
3. **The flash current lasts a few hundred ns, longer than the drift time can explain.** In the 6 mm gap the flash
   waveform has a full width at half maximum of 0.44-0.48 µs. One single deposit gives 0.22-0.26 µs. The unfolded
   current has a 10-90 % width of 0.46-0.60 µs. Lowering the drift field by a factor 4 (drift time 350 → 556 ns,
   Magboltz) widens it by only 40 ns. When the Magboltz drift time is
   removed, the particles arrive over a 10-90 % width of 220-370 ns (FEU 4; 260-490 ns in FEU 5), and half of them
   within 70-110 ns of the first. If the first are the photons, that means neutrons above roughly 70-130 MeV for the
   first half and 9-26 MeV at 90 %. This fits the fast-neutron picture, but it rests on a model fit (section 5).
4. **Across the chamber the flash is not flat, but the per-strip gain is.** The single deposits after the flash have
   the same median amplitude in every 25 mm band to 2-6 % (rms), so the gain is uniform. The flash charge per strip,
   however, varies by 15-30 % (rms of 25 mm bands) in a fixed pattern. The number of single deposits per strip after
   the flash follows the same pattern (correlation 0.86-0.97 in the clean runs). So the pattern is in the number of
   particles reaching each part of the chamber, or in how each part detects them, and it is common to the flash and
   to the later deposits.
5. **Along the vertical (the beam direction), the no-target flash falls with height, and the target-added charge
   rises with height.** Without a target or with lead, the flash charge falls by 10 to 19 % per 100 mm going up
   (6 configurations, each with an error of 4-9 %/100 mm). With the carbon target the vertical profile is flat (+1 to
   +5 ± 4-6 %/100 mm). The ratio carbon / no target rises by +13 ± 2 and +15 ± 2 %/100 mm in the two periods. The
   simulation's fall with height is therefore seen without a target. In July the profile was flat to 6 % (along y).
6. **Moving the chamber from 20 to 55 cm divides the flash charge by 2.3-3.1 with the B4C target and by 1.6 with lead.**
   A source along the beam line (1/r) predicts about 2.4-2.75, a point source at the target (1/r²) predicts 6-7.6.
   So the flash does not come from a point at the target. The lead case falls even less, which suggests a part that
   does not depend on the distance. The nBLM detectors were removed at the same access, so the comparison is not clean.

These results support the fast-neutron picture of the July study: the extra charge from a light target arrives
on neutron time-of-flight times, and lead, a strong photon absorber and producer, changes little.

## 1. Data, settings and how the charge is measured

- Chamber mx17_1, He/C2H6 96.5/3.5, resistive Micromegas with a 0.78 mm strip pitch, 512 strips per view. FEU 4 and
  FEU 5 read the two views. 510 samples of 20 ns (500 before 18 Feb), PS trigger delayed 9.4 µs, no zero suppression,
  no common-mode subtraction. DREAM register 1 = 0x891F / 0xD023 (180 ns peaking, 600 fC range), the same as July
  run_6. So 1 fC is 104.5 ADC × sample of pulse area (dream_lowgain calibration). If the range were 200 fC instead,
  every charge here would be 3 times smaller; the ratios would not change.
- Pedestals come from the DAQ's own pedestal file of each run (*_ped.prg). The upper rail is 4090 ADC.
- Each sub-run (one resist voltage, 5 minutes) is reduced to per-event, per-strip areas and per-connector waveforms
  (reduce.py). The decoded files were then deleted.
- Each pulse is matched to the PS intensity (FTN.BCT.477) by time. All pulses are matched (correlation 0.98-0.99).
  Dedicated pulses (> 600 × 10^10 protons, mean 840 × 10^10, spread 0.5 %) are used throughout.
- **Pickup.** With 0 V on the resist and drift, the strips still show a signal from the flash. This pickup is 0-23 %
  of the flash charge at the voltages used here (charge.py). FEU 5 connector 1 (50-100 mm) carries no signal in the
  late-February runs (it was sent to the n_TOF DAQ on 27 Feb) and is masked.
- **The difference method.** We take the flash as the mean waveform at a voltage V_hi minus the mean waveform at a
  voltage V_lo, 20-40 V lower. The pickup is the same at both voltages, so it cancels. The avalanche signal does not,
  since it grows by a factor e every 36-43 V. V_hi is the highest voltage where fewer than 2 % of the strip-pulses
  touch the upper rail (flashprofile.choose). The chosen pairs are in the comparison table below.
- **Quality flag.** The two views collect the same avalanche charge, so their normalised flash waveforms must agree.
  In the clean runs they agree to 2-5 % of the peak (rms over 0.4-1.5 µs). In runs 26, 128, 130, 136, 138, 141 and
  in run_139 at 1000 V drift they differ by 9-16 %. In run_139 this is a feature of opposite sign in the two views at
  0.65-0.85 µs, which is pickup that does not cancel. We do not use those runs for timing numbers. Runs 27-33, 84-88,
  126, 131 and run_139 at 500 and 250 V drift are clean.

## 2. Which way is up (orientation)

We pinned the orientation to an external fact, the position of radioactive sources. In run_38 (9 Feb) the Cs-137 and
Y-88 sources hung at the top of the chamber, and in run_39 they were directly below it. With the two fixed spark
spots masked, 27 % of the FEU 4 hit centroids lie above 270 mm and 8 % below 130 mm with the sources at the top. With
the sources below, 8 % lie above 270 mm and 28 % below 130 mm. The FEU 5 centroids hardly move. So FEU 4 measures
the vertical coordinate s4, and s4 increases upward. FEU 5 measures the horizontal coordinate s5. The cosmic test
(muons go down, so their tracks spread along the vertical view) was not decisive, because run_37 contains only a few
events that are not sparks.

The beam travels upward, parallel to the chamber plane, at 20 or 55 cm from the front window. So the vertical axis s4
runs along the beam, and the horizontal axis s5 runs across it.

## 3. Profile across the chamber (question 1)

Figures out/profile_raw.png, out/profile_ratios_*.png, out/gainref.png. Tables results/profile_summary.csv,
results/profile_ratios.csv, results/gainref.csv.

**Method.** For each strip the flash charge is the V_hi - V_lo difference of the dedicated-pulse mean area over
0.4-3 µs (0.4-6 µs for 30 mm). Live strips have a pedestal noise within 0.6-3 times the median and a response above
25 % of the median. Profiles are averaged in 25 mm bands (32 strips) and divided by their mean. The tilt k is a
straight-line fit r(s) = r0 (1 + k (s - 200 mm) / 100 mm), with errors scaled by sqrt(χ²/ndf). The χ²/ndf is 4-15,
because the bands vary more than their statistics allow.

**Gain reference.** The single deposits after the flash (t > 3 µs, 150-3000 ADC above their own baseline) are an
independent probe of the gain. Their median amplitude depends on the local gain but not on how many deposits there
are. In the two cleanest runs it is flat to 2.1 % (run_33, 111,000 deposits) and 5.8 % (run_84, 15,600 deposits) rms
over the 25 mm bands of the vertical view, and 4.7 % and 9 % for the horizontal view. Its correlation with the flash
profile is between -0.56 and +0.21. The count of deposits per strip, however, follows the flash profile with a
correlation of 0.86-0.97 and an rms of 26-30 %. So the gain is uniform to about 5 %, and the flash pattern is in the
number of particles detected per strip. We did not divide the profiles by any gain map, because none is needed at the
5 % level. In the carbon-frame runs (126-141) the post-flash hits contain periodic pickup and this test is weaker.

**Single profiles.** Table 1 lists the profile of every configuration. The rms of the 25 mm bands (25-375 mm) is
15-35 %. That is two to four times the July value (9 % along x, 6 % along y). The structure is the same pattern in
every configuration: the 30 mm / 6 mm ratio (two weeks and a drift-window change apart) has a band rms of only 9 %,
and the carbon-frame / aluminium-frame ratio 9-13 %.

Table 1. Flash profile per configuration (FEU 4 = vertical s4, FEU 5 = horizontal s5; tilt in % per 100 mm,
positive = more charge at larger s).

| configuration | run | V_hi/V_lo [V] | mean flash charge per strip [fC] (V_hi-V_lo) | tilt vertical | tilt horizontal | band rms vert / hor |
|---|---|---|---|---|---|---|
| 6 mm, C frame, lead, 55 cm | 126 | 495/455 | 83 / 79 | -12 ± 6 | -24 ± 3 | 25 / 23 % |
| 6 mm, C frame, B4C, 55 cm | 128 | 490/450 | 68 / 70 | -14 ± 7 | -9 ± 3 | 29 / 17 % |
| 6 mm, C frame, B4C, 55 cm (repeat) | 130 | 490/450 | 69 / 62 | -13 ± 7 | -15 ± 5 | 25 / 22 % |
| 6 mm, C frame, B4C, 20 cm | 131 | 470/430 | 96 / 90 | +2 ± 8 | -19 ± 5 | 23 / 25 % |
| 6 mm, C frame, lead, 20 cm | 136 | 480/440 | 92 / 84 | -10 ± 6 | -7 ± 3 | 22 / 16 % |
| 6 mm, C frame, empty holder, 20 cm | 138 | 480/440 | 85 / 82 | -11 ± 4 | -6 ± 5 | 19 / 40 % |
| 6 mm, C frame, carbon, 20 cm | 139 | 460/420 | 115 / 103 | +4 ± 5 | -17 ± 4 | 19 / 20 % |
| 11 mm, C frame, carbon, 20 cm | 141 | 430/410 | 109 / 107 | +1 ± 8 | -23 ± 6 | 27 / 27 % |
| 30 mm, Al frame, none, 20 cm | 26 | 400/360 | 128 / 115 | -19 ± 6 | -20 ± 4 | 27 / 22 % |
| 30 mm, Al frame, lead, 20 cm | 27 | 420/380 | 236 / 213 | -19 ± 6 | -27 ± 4 | 27 / 26 % |
| 30 mm, Al frame, B4C, 20 cm | 30 | 420/380 | 185 / 168 | -6 ± 10 | -21 ± 5 | 27 / 29 % |
| 30 mm, Al frame, carbon, 20 cm | 33 | 400/360 | 482 / 448 | +1 ± 4 | -27 ± 4 | 15 / 24 % |
| 6 mm, Al frame, carbon, 20 cm | 84 | 460/420 | 170 / 152 | +5 ± 6 | -22 ± 4 | 20 / 21 % |
| 6 mm, Al frame, lead, 20 cm | 86 | 470/430 | 61 / 54 | -16 ± 9 | -15 ± 4 | 35 / 17 % |
| 6 mm, Al frame, B4C, 20 cm | 88 | 470/430 | 84 / 75 | -10 ± 9 | -16 ± 3 | 27 / 18 % |

(The tilts with the pickup subtracted from the V_hi charge instead of the difference agree within 0-5 %/100 mm, except
the horizontal tilt of run_138: -6 → +4.)

**Vertical (along the beam).** Without a target or with lead, the six profiles fall going up, by -10 to -19 %/100 mm;
their weighted mean is -14 ± 2.4 %/100 mm. That mean includes whatever smooth trend the fixed pattern of the chamber
has, and the six errors are not independent of it. With the carbon target the four profiles are flat (+1 to +5 %,
each ± 4-8 %). B4C lies in between (-14 to +2). The ratios cancel the common pattern (Table 2): carbon / no target rises
upward by +13.4 ± 2.2 (6 mm) and +15.4 ± 1.6 %/100 mm (30 mm), B4C / no target by +10 to +15 %/100 mm, and lead / no
target by +1.1 ± 1.5 %/100 mm. So the charge that a light target adds is spread with more at the top, and the
no-target flash has more at the bottom. We do not know the target height relative to the chamber centre in February
(the logbook gives no height, and run_139 says the carbon target was only "roughly aligned"), so we cannot say whether
the target-added charge peaks at the target's projection.

**Horizontal (across the beam).** All fifteen profiles fall toward large s5, by -6 to -27 %/100 mm; the flash is
highest at s5 ≈ 40-190 mm. A source on the beam line would make the profile peak at the beam's projection and be
flatter at 55 cm than at 20 cm. We do not see that flattening (lead: -24 at 55 cm, -7 at 20 cm; B4C: -9 / -15 at 55
cm, -19 at 20 cm). Only a weak note ("top left" sources) suggests that low s5 is on the left, so we do not name the
side.

Table 2. Ratios of profiles, strip by strip (common pattern cancelled); tilt in % per 100 mm.

| ratio | tests | tilt vertical | tilt horizontal | band rms vert / hor | χ²/ndf vert / hor |
|---|---|---|---|---|---|
| run_130 / run_128 (same B4C 55 cm, 2.5 h apart) | repeatability | -4.0 ± 4.3 | -7.4 ± 5.9 | 22 / 21 % | 12 / 7 |
| B4C 20 cm / 55 cm (131/128) | distance | +18.4 ± 3.2 | -6.0 ± 3.6 | 23 / 22 % | 5 / 10 |
| lead 20 cm / 55 cm (136/126) | distance | +0.8 ± 3.3 | +15.7 ± 5.1 | 12 / 25 % | 7 / 11 |
| lead / B4C at 55 cm | target | -5.4 ± 3.9 | -5.4 ± 3.8 | 19 / 20 % | 10 / 10 |
| lead / B4C at 20 cm | target | -11.7 ± 3.3 | +11.4 ± 3.6 | 23 / 15 % | 10 / 8 |
| empty / B4C at 20 cm | target | -14.9 ± 2.5 | +10.2 ± 4.0 | 20 / 24 % | 5 / 15 |
| carbon / empty at 20 cm (139/138) | target | +13.4 ± 2.2 | -1.9 ± 3.6 | 20 / 24 % | 5 / 15 |
| carbon / none, 30 mm (33/26) | target | +15.4 ± 1.6 | -1.8 ± 1.1 | 16 / 7 % | 11 / 8 |
| lead / none, 30 mm (27/26) | target | +1.1 ± 1.5 | -3.9 ± 1.2 | 7 / 8 % | 10 / 7 |
| B4C / none, 30 mm (30/26) | target | +10.3 ± 2.6 | -2.2 ± 5.0 | 17 / 25 % | 4 / 14 |
| 11 mm / 6 mm carbon (141/139) | gap | -4.7 ± 4.5 | -0.7 ± 4.5 | 16 / 20 % | 10 / 15 |
| 30 mm / 6 mm carbon, Al frame (33/84) | gap | -2.5 ± 1.8 | -1.3 ± 1.8 | 9 / 7 % | 9 / 14 |
| C frame / Al frame, carbon (139/84) | frame | +3.6 ± 1.6 | +7.4 ± 2.6 | 9 / 13 % | 4 / 7 |
| C frame / Al frame, lead (136/86) | frame | +7.5 ± 3.7 | +11.3 ± 4.8 | 13 / 16 % | 11 / 10 |

The repeatability control (runs 128 and 130, the same B4C configuration at 55 cm, 2.5 hours apart) has no tilt
(-4 ± 4 %/100 mm), but its bands differ by 22 % rms in a smooth wave. Between those two runs there was an access:
Stephan's circuit was attached, FEU 5 connectors 0 and 1 were moved to FEU 6, and a copper board was being prepared
for the back of the detector. So the control is not a pure repeat, and we take ±4 %/100 mm as the floor for a tilt
and about 20 % as the floor for band-by-band structure in the late-February ratios. The tilts in the target ratios
(+10 to +15 %/100 mm, in two independent periods) are three to five times that floor. The 20/55 cm tilts disagree
between B4C (+18 vertical) and lead (+16 horizontal), so we draw nothing from them.

## 4. Total flash charge: target, distance, gap (question 1)

Figure out/charge_vs_V.png. Tables results/charge_points.csv, results/charge_fits.csv.

**Method.** For each sub-run, the mean flash charge per live strip (0.4-3 µs, or 0.4-6 µs for 30 mm) minus the same
in the run's 0 V / 0 V sub-run, divided by the matched proton intensity, is fitted with ln Q = a + (V - V0)/λ over the
non-railing voltages. Q(V0) at V0 = 450 V (6 and 11 mm) or 380 V (30 mm) is the comparison number. Its error is from
the fit, scaled by sqrt(χ²/ndf). A second fit leaves the voltage-independent level free instead of subtracting the
0 V sub-run (column "free"); the two agree within 5-10 % for the strong signals and differ by up to 30 % for the weak
ones (empty, lead), which is the systematic error of the pickup treatment there. The e-folding voltage λ is 36-43 V
in every configuration.

Table 3. Flash charge per strip per 10^12 protons at V0, FEU 4 (FEU 5 in brackets), dedicated pulses.

| configuration | run | V0 | Q [fC] | Q "free" | ratio to reference |
|---|---|---|---|---|---|
| 30 mm, none (reference) | 26 | 380 | 15.6 ± 0.2 (10.7) | 15.6 | 1 |
| 30 mm, lead | 27 | 380 | 18.2 ± 0.2 (12.9) | 18.6 | 1.17 ± 0.02 (1.20) |
| 30 mm, B4C (8 pulses per sub-run) | 30 | 380 | 27.5 ± 2.3 (19.2) | 27.3 | 1.77 ± 0.15 (1.79) |
| 30 mm, carbon | 33 | 380 | 69.1 ± 0.6 (48.1) | 70.3 | 4.44 ± 0.06 (4.47) |
| 6 mm C frame, empty holder (reference) | 138 | 450 | 6.07 ± 0.13 (4.57) | 4.58 | 1 |
| 6 mm C frame, lead | 136 | 450 | 6.82 ± 0.16 (5.24) | 4.94 | 1.12 ± 0.04 (1.15) |
| 6 mm C frame, B4C | 131 | 450 | 10.35 ± 0.13 (9.00) | 9.35 | 1.71 ± 0.04 (1.97) |
| 6 mm C frame, carbon | 139 | 450 | 16.5 ± 0.15 (12.6) | 15.7 | 2.72 ± 0.06 (2.76) |
| 6 mm Al frame, lead (reference) | 86 | 450 | 7.22 ± 0.07 (5.94) | 6.69 | 1 |
| 6 mm Al frame, B4C | 88 | 450 | 10.50 ± 0.09 (8.63) | 9.53 | 1.45 ± 0.02 (1.45) |
| 6 mm Al frame, carbon | 84 | 450 | 27.4 ± 0.25 (22.0) | 25.7 | 3.80 ± 0.05 (3.71) |
| 6 mm C frame, lead, 55 cm | 126 | 450 | 4.14 ± 0.05 (3.39) | 3.39 | 20/55 cm: 1.65 ± 0.05 (1.55) |
| 6 mm C frame, B4C, 55 cm | 128 | 450 | 3.76 ± 0.07 (3.96) | 3.76 | 20/55 cm: 2.75 ± 0.06 (2.27) |
| 6 mm C frame, B4C, 55 cm, repeat | 130 | 450 | 3.34 ± 0.06 (3.73) | 4.15 | 130/128: 0.89 ± 0.02 (0.94) |
| 11 mm C frame, carbon (3 points) | 141 | 450 | 54.6 ± 2.3 (51.6) | - | 11/6 mm: 3.3 (4.1) |

**Controls for gain drift.** The same target in the aluminium frame (21-22 Feb) and the carbon frame (28 Feb), eight
days and a remounting apart, gives the same charge for lead (0.94) and B4C (0.99). So the gain at a given voltage was
reproducible to about 5 % over that week. For the carbon target it is 0.60: the carbon target was moved in between and
"roughly aligned" in run_139, so its position matters. The same-day repeat (130/128) gives 0.89 and 0.94, with the
access described above in between. We therefore quote target ratios only within one period and take 10 % as their
systematic error.

**Targets.** In both periods the ordering is carbon (×2.7-4.4) > B4C (×1.5-1.8) > lead (×1.1-1.2) ≈ nothing. The
logbook says the carbon target is a large cylinder, while the B4C (2.5 mm) and lead targets are thin discs; their
masses are not recorded. So we can say that the added charge grows with the amount of light material in the beam,
and that a lead disc adds little. We cannot say how it scales per gram. (The logbook reading that lead is "primarily
a gamma-producing target" is not tested here beyond this: lead adds 12-17 % of charge.)

**Distance.** From 20 to 55 cm (front window to target centre) the charge falls by 2.75 (B4C; 3.10 with the repeat)
in FEU 4 and 2.3-2.4 in FEU 5, and by 1.65 / 1.55 with lead. A line source along the beam (1/r) predicts 2.4-2.75
depending on where in the chamber the distance is taken; a point source at the target (1/r²) predicts 5.8-7.6. So
the flash is not a point source at the target. The lead runs at 55 cm (run_126) followed a 2-hour gas flush
(Ar/CO2 → He/Eth) and their 20 cm partner is 12 hours later. The nBLM detectors stood next to the chamber at 55 cm and
were removed at the move. These simultaneous changes make the distance ratio uncertain by more than its statistics.

**Gap.** At the same resist voltage the 11 mm gap gives 3.3-4.1 times the 6 mm charge (run_141 against run_139, only
three non-railing points; the gas was "still flushing the air" after the detector was opened). The 30 mm gap railed
already at 400-420 V, so a comparison with 6 mm needs an extrapolation over 70 V (×5); we do not quote it. In run_139
the charge at 450 V rises from 138 to 199 to 265 fC when the drift voltage is lowered from 1000 to 500 to 250 V,
because the mesh lets more electrons through at a lower drift field (logbook, Stephan). So any gap comparison at
different drift fields carries a factor up to 2 from mesh transparency.

**Pulse-to-pulse fluctuation.** At fixed proton intensity (spread 0.5 %), the strip-averaged flash charge of single
pulses varies by 8-17 % rms at 20 cm and 18-37 % at 55 cm (ev_rms in results/charge_points.csv). We did not separate
this into flash fluctuation and noise.

## 5. Time structure on DREAM (question 2)

Figures out/timeprof_gaps.png, out/timeprof_drift_fields.png, out/timeprof_kernel.png, out/arrival_fits.png,
out/excess_current.png. Tables results/timeprof.csv, results/single_deposit_response.csv, results/arrival.csv,
results/excess.csv, results/vdrift_he_eth.csv.

**Time axis.** Times are given in the DREAM window, which opens at a fixed delay after the PS trigger. In runs 26-33
(500 samples, early February) the flash and the pickup both appear about 0.3 µs earlier than in later runs (the steepest
pickup edge is at 0.40 µs in run_33 and at 0.60-0.76 µs in runs 84-139). So absolute times cannot be compared across 18 Feb; widths can. We do not know the
photon arrival time in the window from these data, so we refer times to the onset of the current.

**Single-deposit response.** The average of late (> 4 µs), isolated, unsaturated hits has a full width at half
maximum of 200-260 ns (110-6,700 hits per run), a peak 100 ns after its 50 % rise and an undershoot of 3-9 %. The DREAM
shaper model (180 ns, 50 µs CSA, MX17_Geant) has 298 ns. We use the measured response, which also contains the ion
tail and the spread of one deposit.

**The flash waveform.** In the 6 mm gap the mean flash waveform peaks at 0.94-1.00 µs in the window with a full width
at half maximum of 0.44-0.48 µs in the clean runs: twice the single-deposit width. In the 30 mm gap it is a broad plateau with a width of
2.7-2.9 µs. In the 11 mm gap (run_141) it is 1.2-1.4 µs wide and ripples with a 0.4 µs period; that run has pickup that
does not cancel and the gas was still flushing, so we do not use it for numbers.

**Unfolded current.** The current is unfolded on a 20 ns grid with the measured response (non-negative, smoothness
regularised; tp_lib.unfold_auto). Between 0.4 and 1.4 µs, in the clean 6 mm runs, it starts (10 %) at 0.53-0.55 µs,
reaches half (50 %) at 0.74-0.77 µs and 90 % at 1.00-1.14 µs. The 10-90 % width is 0.46-0.52 µs in FEU 4 and 0.54-0.60
µs in FEU 5. In the 30 mm gap the 10-90 % width is 2.26-2.33 µs.

Table 4. Time structure per configuration (clean = the two views agree within 5 %).

| configuration | run | view | waveform FWHM [µs] | current t10 / t50 / t90 [µs] | 10-90 width [µs] | fraction after 1.4 µs | views disagree (clean < 6 %) |
|---|---|---|---|---|---|---|---|
| 6 mm Al frame, lead | 86 | FEU 4 | 0.46 | 0.53 / 0.74 / 1.01 | 0.48 | 0.11 | 3 % (clean) |
| 6 mm Al frame, lead | 86 | FEU 5 | 0.48 | 0.54 / 0.77 / 1.09 | 0.55 | 0.13 | 3 % (clean) |
| 6 mm Al frame, B4C | 88 | FEU 4 | 0.46 | 0.54 / 0.74 / 1.00 | 0.46 | 0.25 | 3 % (clean) |
| 6 mm Al frame, B4C | 88 | FEU 5 | 0.46 | 0.54 / 0.75 / 1.08 | 0.54 | 0.29 | 3 % (clean) |
| 6 mm Al frame, carbon | 84 | FEU 4 | 0.46 | 0.54 / 0.74 / 1.03 | 0.49 | 0.27 | 3 % (clean) |
| 6 mm Al frame, carbon | 84 | FEU 5 | 0.46 | 0.54 / 0.76 / 1.12 | 0.58 | 0.30 | 3 % (clean) |
| 6 mm C frame, empty, 20 cm | 138 | FEU 4 | 0.40 | 0.60 / 0.78 / 1.06 | 0.47 | 0.13 | 16 % (no) |
| 6 mm C frame, empty, 20 cm | 138 | FEU 5 | 0.42 | 0.54 / 0.79 / 1.16 | 0.62 | 0.19 | 16 % (no) |
| 6 mm C frame, lead, 20 cm | 136 | FEU 4 | 0.44 | 0.59 / 0.77 / 1.02 | 0.43 | 0.16 | 11 % (no) |
| 6 mm C frame, lead, 20 cm | 136 | FEU 5 | 0.46 | 0.55 / 0.78 / 1.10 | 0.56 | 0.21 | 11 % (no) |
| 6 mm C frame, B4C, 20 cm | 131 | FEU 4 | 0.46 | 0.53 / 0.74 / 1.05 | 0.52 | 0.23 | 4 % (clean) |
| 6 mm C frame, B4C, 20 cm | 131 | FEU 5 | 0.44 | 0.55 / 0.75 / 1.14 | 0.60 | 0.30 | 4 % (clean) |
| 6 mm C frame, carbon, 20 cm, drift 1000 V | 139 | FEU 4 | 0.40 | 0.61 / 0.76 / 1.11 | 0.50 | 0.31 | 15 % (no) |
| 6 mm C frame, carbon, 20 cm, drift 1000 V | 139 | FEU 5 | 0.40 | 0.51 / 0.77 / 1.16 | 0.65 | 0.35 | 15 % (no) |
| 6 mm C frame, carbon, drift 500 V | 139 | FEU 4 | 0.52 | 0.58 / 0.80 / 1.08 | 0.51 | 0.20 | 4 % (clean) |
| 6 mm C frame, carbon, drift 500 V | 139 | FEU 5 | 0.52 | 0.56 / 0.80 / 1.12 | 0.56 | 0.26 | 4 % (clean) |
| 6 mm C frame, carbon, drift 250 V | 139 | FEU 4 | 0.58 | 0.58 / 0.83 / 1.12 | 0.54 | 0.18 | 5 % (clean) |
| 6 mm C frame, carbon, drift 250 V | 139 | FEU 5 | 0.58 | 0.57 / 0.83 / 1.15 | 0.57 | 0.23 | 5 % (clean) |
| 6 mm C frame, lead, 55 cm | 126 | FEU 4 | 0.46 | 0.54 / 0.75 / 1.02 | 0.48 | 0.06 | 5 % (clean) |
| 6 mm C frame, lead, 55 cm | 126 | FEU 5 | 0.46 | 0.54 / 0.76 / 1.09 | 0.55 | 0.13 | 5 % (clean) |
| 6 mm C frame, B4C, 55 cm | 128 | FEU 4 | 0.44 | 0.54 / 0.77 / 1.05 | 0.50 | 0.17 | 9 % (no) |
| 6 mm C frame, B4C, 55 cm | 128 | FEU 5 | 0.50 | 0.58 / 0.80 / 1.12 | 0.54 | 0.23 | 9 % (no) |
| 6 mm C frame, B4C, 55 cm (repeat) | 130 | FEU 4 | 0.46 | 0.57 / 0.75 / 0.99 | 0.42 | 0.15 | 12 % (no) |
| 6 mm C frame, B4C, 55 cm (repeat) | 130 | FEU 5 | 0.40 | 0.53 / 0.76 / 1.09 | 0.56 | 0.20 | 12 % (no) |
| 11 mm C frame, carbon | 141 | FEU 4 | 1.20 | 0.66 / 0.96 / 1.29 | 0.64 | 0.48 | 16 % (no) |
| 11 mm C frame, carbon | 141 | FEU 5 | 1.40 | 0.61 / 1.01 / 1.31 | 0.70 | 0.56 | 16 % (no) |
| 30 mm Al frame, none | 26 | FEU 4 | 2.94 | 0.54 / 1.72 / 2.87 | 2.33 | 0.02 | 11 % (no) |
| 30 mm Al frame, none | 26 | FEU 5 | 2.82 | 0.61 / 1.78 / 2.92 | 2.30 | 0.04 | 11 % (no) |
| 30 mm Al frame, lead | 27 | FEU 4 | 2.78 | 0.56 / 1.74 / 2.82 | 2.26 | 0.03 | 2 % (clean) |
| 30 mm Al frame, lead | 27 | FEU 5 | 2.74 | 0.58 / 1.76 / 2.85 | 2.27 | 0.04 | 2 % (clean) |
| 30 mm Al frame, B4C | 30 | FEU 4 | 2.74 | 0.64 / 1.91 / 2.95 | 2.31 | 0.08 | 5 % (clean) |
| 30 mm Al frame, B4C | 30 | FEU 5 | 2.70 | 0.69 / 1.96 / 3.00 | 2.30 | 0.13 | 5 % (clean) |
| 30 mm Al frame, carbon | 33 | FEU 4 | 2.74 | 0.65 / 1.89 / 2.94 | 2.29 | 0.08 | 4 % (clean) |
| 30 mm Al frame, carbon | 33 | FEU 5 | 2.78 | 0.71 / 1.97 / 3.02 | 2.31 | 0.10 | 4 % (clean) |

(For 30 mm the statistics start at 0.2 µs and "after" means after 3.5 µs. The 30 mm current already rises at
0.15 µs, so its t10 is not comparable.)

**Drift field.** In run_139 (6 mm, carbon target) the drift voltage was 1000, 500 and 250 V at the same gap. Magboltz
(He/C2H6 96.5/3.5, 450 m, 20 °C; vdrift.py) gives a drift velocity of 1.71, 1.30 and 1.08 cm/µs at 1667, 833 and 417
V/cm, so the drift time across 6 mm is 350, 460 and 556 ns. The measured 10-90 % width of the current changes only
from 0.50 to 0.51 to 0.54 µs (FEU 4; the 1000 V sub-runs carry some uncancelled pickup, the others are clean), and the half-charge time moves later by 70 ns. If the current were a box as long
as the drift time, its 10-90 % width would grow by 0.8 × 206 = 165 ns. So the drift time is not what sets the width
of the 6 mm flash: the particles themselves arrive over several hundred ns.

**Arrival time with the drift removed (arrival.py).** We model the waveform as an arrival-time distribution
(exponentially modified Gaussian plus a Gaussian for the late bump), convolved with a box as long as the Magboltz
drift time and with the measured single-deposit response. In the clean 6 mm runs at 1667 V/cm (runs 84, 86, 88, 126,
131) the fits are good (χ²/ndf 0.4-2.2). The arrival 10-90 % width is 220-370 ns in FEU 4 (carbon 245, B4C 218 and
307, lead 365 and 310 ns) and 260-490 ns in FEU 5. Half of the arrival comes 70-110 ns after its 10 % point. With
L = 19.5 m, and if the 10 % point is the photon time, the half point corresponds to neutrons of roughly 70-130 MeV and
the 90 % point to 9-26 MeV. These energies are only as good as that assumption: we do not see the photon time in the
window.

The model passes only part of its test. At 833 and 417 V/cm (run_139) it returns similar arrival widths (240 and 310 ns
in FEU 4), but the fits are worse (χ²/ndf 4.6-8.6). So the box-drift picture describes the field dependence only
roughly. A second fit with the drift time left free does not constrain it: the drift time and the arrival width
trade against each other and the fit stays at its starting values. For the 30 mm gap the fit with the Magboltz drift
time fails (χ²/ndf 58-76; see below).

**The 30 mm gap.** Magboltz gives 0.78 cm/µs at 200 V/cm, so a 3.8 µs drift time across 30 mm. The flash plateau
lasts only about 3.0-3.1 µs. So either the drift velocity in the February gas was about 25 % higher than Magboltz for
the nominal mixture, or the effective drift length was shorter. We did not resolve this.

**Second component.** Every 6 mm current with a light target has a second bump centred at 1.6-1.8 µs (30-50 % of the
current in the EMG + Gaussian fit). At 20 cm, the fraction of the current after 1.4 µs is 0.11-0.21 with lead,
0.13-0.19 with the empty holder, 0.23-0.30 with B4C and 0.27-0.35 with carbon (Table 4). The target-added current (target minus no
target, each scaled to its charge per proton; excess.py) has 33-58 % of its charge after 1.4 µs, against 10-13 % for
the reference. Its prompt part (0.4-1.4 µs) has the same half-charge time as the no-target flash (0.72-0.74 µs against
0.74-0.78 µs). The aluminium-frame pairs (runs 84, 86, 88) are clean; the carbon-frame pairs use runs 138 and 139 at
1000 V, whose views disagree by 15-16 %, so they only confirm the pattern. The carbon-frame B4C - empty pair starts 100 ns earlier than its
reference, which we do not understand.

Compared with July: in July 72 % of the charge came 50-400 ns after the photons, and the simulation put 15 % in the
first 40 ns. Here the bulk of the 6 mm flash also arrives over a few hundred ns after its onset, which agrees in scale.

## 6. Single deposits after the flash (question 3, secondary)

Figure out/hits_rate_vs_t.png. Table results/hits_rate.csv.

A deposit is a local maximum after 1.5 µs that rises more than 150 ADC above its own baseline 120-160 ns earlier. The
rate is per dedicated pulse, per live strip, per µs, at one voltage per series. The top axis of the figure gives the
kinetic energy of a neutron with that time of flight (19.5 m, onset at 0.55 µs); this assumes the deposits are made by
neutrons from the pulse.

In the clean aluminium-frame runs the rate falls by two to three decades between 2 and 10 µs, i.e. between neutron
energies of about 1 MeV and 20 keV. Between 3 and 6 µs (about 0.07-0.3 MeV) the carbon target raises the rate by a
factor 8 over no target (30 mm: 0.111 against 0.014 per pulse per strip per µs), B4C by 1.9 and lead by 1.2. In the 6 mm
aluminium-frame runs carbon gives 8 times and B4C 4 times the lead rate. The carbon-frame runs (126-141) show spikes
every 0.4 µs in the hit rate, which is pickup, so they are not used. We did not compare with the argon runs, and we
did not use May: there was not time.

## What this does not establish

- We do not know the photon arrival time in the DREAM window, so we cannot say how long after the photons the flash
  current starts. All times are relative to the onset of the current.
- The orientation (FEU 4 vertical, up = larger s4) was measured on 9 Feb. The chamber was dismounted on 11 Feb and put
  back vertical on 13 Feb. Runs 84-141 assume the same orientation; no external fact checks it after 13 Feb.
- The masses and the vertical positions of the targets are not recorded, so the target ratios cannot be turned into a
  charge per gram, and we cannot tell whether the target-added charge peaks at the target height.
- The fixed 15-30 % pattern across the chamber is common to the flash and the later deposits, and the gain is uniform
  to 5 %. We do not know whether the pattern is in the illumination (shadows of material in front) or in the local
  detection (for example mesh transparency). Its shape does not change between the 6 mm and 30 mm gaps.
- The repeatability control (runs 128/130) had an access with cabling changes between its two runs. It sets a floor of
  about ±4 %/100 mm on tilts and 20 % on band structure, but it is not a pure repeat.
- The 20/55 cm comparison is confounded by the nBLMs (removed at the move), a 12-hour gap and a gas change just before
  run_126. We only conclude that the flash is not a point source at the target.
- The ADC-to-charge factor assumes the 600 fC range (as in July run_6). With the 200 fC range all charges would be 3
  times smaller; ratios and times do not change.
- The decomposition of the 6 mm current into an arrival spread and a drift box relies on Magboltz for the nominal gas.
  In the 30 mm gap the measured plateau is 25 % shorter than the Magboltz drift time, so the drift velocity of the real
  gas is uncertain at that level.
- Runs 26, 128, 130, 136, 138, 141 and run_139 at 1000 V drift carry pickup that does not cancel in the voltage
  difference (the two views disagree by 9-16 %). Their charges are used; their time-structure numbers are indicative.
- Question 3 used only He/C2H6 and no May data. The argon comparison was not done.

## Figures (all in /media/ucla/work/nTof_x17/gamma_flash/earlier/dream_lowhv/out/)

- orientation_cosmics_sources.png: hit centroids with the sources above (run_38) and below (run_39) the chamber, and
  the run_37 cosmic/spark map.
- charge_vs_V.png: flash charge per strip per 10^12 protons against resist voltage, every configuration, both views.
- profile_raw.png: flash charge profile (25 mm bands, divided by the mean) along s4 (vertical) and s5, every
  configuration.
- profile_ratios_target.png, profile_ratios_distance.png, profile_ratios_gap.png, profile_ratios_frame.png,
  profile_ratios_repeatability.png: strip-by-strip ratios of profiles with their straight-line tilts.
- gainref.png: flash profile, late-deposit median amplitude (gain) and late-deposit count per strip, runs 84, 139, 33,
  131.
- timeprof_kernel.png: measured single-deposit response per run against the DREAM shaper model.
- timeprof_gaps.png: flash waveform and unfolded current for the 6 mm (two frames), 11 mm and 30 mm gaps.
- timeprof_drift_fields.png: the same for run_139 at drift 1000, 500 and 250 V.
- arrival_fits.png: fits of arrival time (EMG + bump) ⊗ drift box ⊗ measured response to the flash waveforms.
- excess_current.png: current with a target, without it, and the difference (added by the target).
- hits_rate_vs_t.png: rate of single deposits after the flash against time, by target, four series.

## Scripts (in /home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/earlier_tests/dream_lowhv/)

- fetch.py: copy selected sub-runs (decoded_root or hits_root of chosen FEUs, small files) from EOS (xrd venv).
- lh_io.py: file access, pedestals from *_ped.prg, strip positions, HV, PS-intensity matching.
- reduce.py: per-sub-run caches (areas, rails, per-connector waveforms, post-flash hits, snippets).
- pipeline.py: fetch → reduce → delete raw, for the run lists used here.
- scan.py: per-sub-run summary of one run (rail fraction, charge, pickup), and the live-strip mask.
- configs.py: the fifteen configurations with their logbook notes.
- orientation.py: which view is vertical and which end is up (sources, cosmics). Its hits_root inputs were deleted to
  save space; fetch them again with `fetch.py feb run_37 ALL --hits --no-root` (and run_38, run_39).
- flashprofile.py: profiles, tilts and ratios (Tables 1-2).
- gainref.py: gain reference from post-flash deposits.
- charge.py: charge against voltage and Q(V0) (Table 3).
- tp_lib.py: waveforms, measured response, unfolding, fits.
- timeprof.py: waveforms, unfolded currents, response (Table 4).
- vdrift.py: Magboltz drift velocity in He/C2H6 96.5/3.5 at the February drift fields (Garfield environment).
- arrival.py: arrival-time spread with the drift time removed.
- excess.py: current added by a target.
- hits.py: single-deposit rate after the flash (question 3).
