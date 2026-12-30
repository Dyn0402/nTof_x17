# Absolute gas gain of chambers A, C (and D) at the n_TOF production voltages, from cosmic muons in run_149
Date: 2026-12-03. Code: ntof_gamma_flash/abs_gain/ (ag_io.py, extract.py, wmodel.py, analyse.py, heed/).
Caches and data copies: /media/ucla/work/nTof_x17/gamma_flash/abs_gain/. Figures: /media/ucla/work/nTof_x17/gamma_flash/out/abs_gain/.
Tables: results/gain_summary.csv, results/qtotal_conversion.csv, results/heed_scan.csv, results/gain_inputs.json.

1. QUESTION
We want the number of electrons collected per primary ionisation electron (the gas gain G) of chambers A (det3) and
C (det6), and D (det7) if possible, at the August 2026 production voltages: resist A 540 V, C 525 V, D 520 V, drift
700 V, Ar/iC4H10 90/10. The gain converts the avalanche charge of the gamma flash (142 nC in A and 99 nC in C per
dedicated pulse, from the HV supply current) into a number of primary electrons.

2. DATA AND SETTINGS
- run_149 (6 August 2026) is a beam-off cosmic run at the run_79 operating point. The trigger is any plastic
  scintillator single. The readout is RAW: no zero suppression, so every strip and every sample is recorded and no
  charge is lost to a threshold. 20 samples of 60 ns (1200 ns), latency 27.
- We used five 15-minute sub-runs (cosbounce_cos_0000 to 0004), copied from EOS (FEUs 1, 2, 3, 4, 7, 8).
- The run's own Tcm_Mx17_July.cfg sets DREAM register 1 = 0x891F 0xD023 (180 ns peaking, the same as run_6) and
  registers 6 and 7 = 0xFFFF on every FEU, which the cfg labels the 600 fC range. RdClk_Div 4.0 (the noisy
  post-23-July configuration). Feu_Pulser_Enable 0. We found no charge-injection or test-pulse data anywhere in the
  campaign (the 28 July "pulser" runs are trigger-rate tests; the mesh-injection legs were off).
- Selection: pass-1 tracks (stage3_vt) with gated = True, one candidate in each view, both views quality_ok, and only
  one track in that chamber in the event. This gives 2109 tracks in A, 1846 in C and 558 in D. Mean cos(theta) to
  the chamber normal is 0.92 in all three.

3. METHOD
a) Charge per view. For each event we take the pedestal-subtracted area (sum of the 20 samples) of every strip within
   5 mm of the track extent (the extent runs from p0 to p0 + w T). The pedestal of a channel is the median over the
   file. The coherent noise of each 64-channel DREAM chip (60-70 ADC rms per sample) is removed by subtracting the
   median of the chip's channels that are more than 15 mm from the track. Hot and dead channels (noise > 3x or
   < 0.4x the median) are replaced by their neighbours. This matters for C x, where channels 244 and 500 sit near
   the rail.
b) Checks on the region. The charge is complete at 3-5 mm. Going from 5 mm to 15 mm changes it by -0.3 % (A),
   +0.1 % (C) and +2.6 % (D). The mean residual per strip 6-14 mm from the track gives a baseline correction of
   -0.5 % (A), 0.0 % (C) and +1.9 % (D). With no common-mode subtraction the off-track strips carry +50 to +60
   ADC·sample each in A, so the subtraction is essential.
c) Record window. Since the drift column is long (A ~720 ns, C ~1000 ns at v = 39.6 / 28.8 um/ns), the end of the
   signal falls near or after the end of the record. We stacked the x+y summed waveforms aligned on the pass-1 t0.
   This gives the mean column response (figure window_template.png). For C and D the falling edge was completed
   with A's falling edge, scaled and shifted. The mean fraction of the charge inside the record is 0.970 (A),
   0.903 (C) and 0.916 (D). Each event is divided by its own fraction.
d) ADC to charge. On the 600 fC range the nominal DREAM gain is 4096/600 = 6.83 ADC per fC at the peak. The shaper
   model (MX17_Geant DreamShaper, 180 ns) has an impulse-response area of 306.1 ns per unit peak. So 1 fC gives
   34.8 ADC·sample (60 ns samples). Using the area removes the ballistic deficit.
e) Charge on the readout to avalanche charge. 85 % of the charge on the resistive layer is imaged on the pad plane
   (board electrostatics W2; the mesh takes the rest). Both views are in the same pad plane, so we sum x and y.
   The measured x/y ratio is 0.99 (A) and 0.96 (C), consistent with an equal split. It is 0.71 in D.
f) Primary ionisation. We ran Garfield++ Heed (heed/heed_muon.cc) for mu- crossing 28.4 mm of Ar/iC4H10 90/10 at
   960 mbar and 295 K, with delta electrons transported in the gas (results/heed_scan.csv). The mean number of
   electrons per 28.4 mm at normal incidence is 226 at 0.5 GeV (minimum), 235 at 1 GeV, 251 at 2 GeV, 268 at
   4 GeV, 288 at 10 GeV and 308 at 50 GeV. At NTP the 4 GeV number is 287 (+7 %, the density ratio). Heed's
   mean is about 20 % below the textbook N_T (0.9 x 94 + 0.1 x 195 = 104 /cm at NTP). This is because energetic delta
   rays leave the gas, and the textbook number counts their full energy. Our tracks are inclined only by 22° on
   average from the chamber normal, while the normal is horizontal. So they are cosmic muons at large zenith angle
   (>= 59°), whose momenta are typically several GeV. We take the 1-10 GeV average as central: 9.17 electrons per
   mm (mean), 7.56 (median), 6.77 (70 % truncated mean). The range is minimum ionising (7.96 per mm, +15 % on G)
   to 10 GeV (10.1 per mm, -9 % on G).
g) Gain. G = (charge x 6242 e/fC / 0.85) / (Heed electrons for the path gap / cos theta). Since the data
   distribution is a Landau convolved with a gain spread, we compute G from the mean, the median and the 70 %
   truncated mean separately. Figure charge_vs_heed.png compares the shapes. The data are wider than Heed on the
   low side, which points to a gain non-uniformity of roughly 20-30 % rms over the chamber area. That does not bias
   the mean, which is the quantity the flash needs.

4. RESULTS
Charge on the readout (x+y, scaled to normal incidence and 28.4 mm, nominal electronics scale):
                     A (540 V)      C (525 V)      D (520 V)
  mean               768 +- 8 fC    715 +- 9 fC    493 +- 13 fC
  median             682 fC         628 fC         427 fC
  tracks used        2109           1814           558
  saturated events   0              0.05 %         0
Gain at the NOMINAL DREAM scale:
  G from the mean    21,700         20,200         13,900
  G from the median  23,300         21,500         14,600
  G from trunc. 70 % 21,600         20,000         12,600
The three estimators agree to within 8 % in A and C. So the result does not hinge on the Landau tail.

Best estimate. The TPOT bench measured the DREAM gain to be 10-19 % below nominal. We apply 1/0.86 = 1.16 to the
nominal-scale result:
  G_A(540 V) = 2.5e4      G_C(525 V) = 2.3e4      G_D(520 V) ~ 1.6e4 (low quality, see below)
At the nominal electronics scale (no bench correction) these are 2.2e4, 2.0e4 and 1.4e4.
As a cross-check, Garfield++/Magboltz with Penning transfer (garfield_sim/results/Ar_iC4H10_90_10_CERN_450m.json,
150 um gap, 961 mbar) gives 25,200 at 540 V and about 16,500 at 525 V. A agrees with it, and C is about 40 % above
it. The current knowledge of "3e3 to 1e4, assumed" is too low by a factor of 2.5 to 8.

Uncertainty budget on G (A and C; one sigma, roughly):
  electronics scale (no pulser calibration; nominal vs bench -10..-19 %)     +-15 % around the bench-corrected value
  imaging fraction 0.85 (W2 model; W1 grounded-gap model gives 0.665)        +28 % / -5 %
  primary ionisation: momentum mix (min-ion to 10 GeV)                       +15 % / -9 %
  primary ionisation: Heed model, plus delta rays from cathode and windows
    that are absent in a bare slab (would lower G)                           +-10 %
  gap 28.4-31.1 mm (per-mounting, n_TOF gap not measured separately)         +-5 %
  record-window completion (A 3 %, C 10 % correction)                        A +-1.5 %, C +-5 %
  baseline / common mode / region margin                                     <= 1 % (A, C), 3 % (D)
  saturation                                                                 negligible (0-0.05 % of events)
  attachment (A dry, C ~0.5 % water; flat plateau in the column response)    < 5 % (would raise G)
  mesh electron transparency (taken as 1)                                    0 to +5 %
  statistics                                                                 1 %
Combined, roughly +35 % / -25 %. So G_A(540 V) = 2.5e4, with a 1-sigma range of about 1.9e4 to 3.4e4, and
G_C(525 V) = 2.3e4, with a range of about 1.7e4 to 3.1e4. The A/C ratio (1.07) is better known (about +-7 %),
because the scale, imaging and ionisation factors are common to both chambers.

Chamber D is noisier (chip common mode 230-330 ADC rms against 40-90 in A and C). Its x/y ratio is 0.71, and its
pass-1 q_total has outliers. Its gain of about 1.4e4 (nominal scale) to 1.6e4 should be read as indicative only,
with roughly +-40 %.

5. CONVERSION OF THE PASS-1 FIT UNIT
Taken as the median of event ratios. The means are spoiled by q_total outliers in C and D. The correlation with
q_total is 0.99 in A.
  1 q_total unit = 5.3 ADC·sample of raw area (x+y, 60 ns samples) = 0.158 fC (A), 0.169 fC (C), 0.163 fC (D)
  on the readout, at the nominal scale. That is 0.18-0.20 fC with the bench correction.
  Electrons on the readout per q_total unit = 0.16 fC x 6242 = ~1.0e3 (nominal), so ~1.2e3 avalanche electrons
  per unit after the imaging fraction, and ~0.05 primary electrons per unit at G = 2.5e4.
  Peak-sum (pedestal-only peak per strip, summed): 1 ADC = 0.135 fC in A and C.
A typical horizontal cosmic MIP has q_total ~ 4,700 (A) and 4,200 (C) as the median.

6. VOLTAGE DEPENDENCE (transport of G_A to 500-570 V)
None of the n_TOF cosmic runs scans the resist voltage. Every beam-off cosmic run is at the production point, so
we have no in-situ slope.
- Bench (rerun/paper1_charge): d ln Q/dV = 0.414 per 10 V on det3 (A) over 425-495 V, which is an e-fold of 24 V
  (x2 every 17 V), and 0.364 per 10 V on det6 (C, e-fold 27 V). That is the bench gas (stated as Ar/iso 95/5,
  not 90/10), and the ladder steepens with voltage (0.38 to 0.48 per 10 V).
- Garfield 90/10 at 961 mbar: an e-fold of 31-33 V between 500 and 570 V.
- run_6 DREAM flash (Ar/CF4/iso, 435-285 V): an e-fold of 34-36 V.
Transport of G_A = 2.5e4 at 540 V: at 500 V, 4.8e3 (24 V e-fold) to 7.2e3 (32 V); at 520 V, 1.1e4 to 1.35e4;
at 560 V, 4.7e4 to 5.8e4; at 570 V, 6.4e4 to 8.8e4. The span between the two slopes is the transport
uncertainty, and it adds to the 540 V budget.

7. WHAT THIS MEANS FOR THE FLASH
**Corrected 2026-12-30:** 142 and 99 nC belong to pulses of 7.1e12 protons. Per 8.5e12 protons the supply gives 170 and 121 nC, and the supply current is
1.32 (A) and 1.34 (C) times the avalanche charge. The primaries become 3.2e7 (A) and 2.4e7 (C). The lines below keep the old values.
The resist supply integrates the avalanche electrons that land on the resistive anode, so N_primary = Q / (G e):
  A: 142 nC / (1.602e-19 C x 2.5e4) = 3.5e7 primary electrons per dedicated pulse (4.1e7 at the nominal scale)
  C:  99 nC / (1.602e-19 C x 2.3e4) = 2.6e7 primary electrons per dedicated pulse (3.1e7 at the nominal scale)
  The range is +-35 % from the gain alone.
Mean primary electrons per MIP crossing the gap at normal incidence (Heed, 960 mbar, 1-10 GeV muons): 260 in A
(28.4 mm) and 263 in C (28.7 mm). The range is 226 (minimum ionising) to 288 (10 GeV). The flash is therefore about
1.4e5 MIP-equivalents per dedicated pulse in A, and 1.0e5 in C.
The 668 pC on one strip is readout charge, so it is divided by 0.85 and G: 668 pC / (0.85 x 2.5e4 x e) = 2.0e5
primary electrons' worth of avalanche on that strip's area. This assumes the 668 pC is the strip's own image, as
measured.

8. ASSUMPTIONS
- The cfg 0xFFFF reading is the 600 fC range. The nominal 4096 ADC per range is taken as the gain, and the bench
  correction is 1/0.86. No MX17 FEU was ever pulsed.
- The shaper model area of 306 ns per unit peak is taken as exact. The pole-zero residual changes it by 1-4 %
  (dream_lowgain).
- The imaging fraction is 0.85, with an equal x/y split. The mesh transparency is 1.
- Heed in a bare slab gives the primary ionisation. The muon momentum mix is 1-10 GeV (horizontal cosmics), and
  there is no electron or soft component.
- The gaps are the bench v_ang x T values (A 28.4, C 28.7, D 29.7 mm).
- The pass-1 t0 aligns the column response. The falling edge of the C and D columns has A's shape.
- The gain is the same during a cosmic event and during the flash.

9. WHAT THIS DOES NOT ESTABLISH
- The electronics scale is not calibrated. A factor of 1.2 either way is possible, and it is the largest single term
  together with the imaging fraction.
- The momentum spectrum and composition of the selected tracks are not measured. If a sizeable part is soft
  electrons from hall radioactivity (near minimum ionising), the gain is up to 15 % higher than quoted.
- The gain under the flash. The flash deposits ~1e5 MIP-equivalents within a microsecond. Space charge and the
  voltage drop on the resistive layer can lower the effective gain. run_6 showed the resist current rising with a
  10 V e-fold against the DREAM charge's 34 V, so the supply charge and the prompt charge are not proportional
  there. If the effective gain during the flash is lower than the cosmic gain, the primary counts above are lower
  limits.
- No in-situ gain-vs-voltage slope in 90/10. The 500-570 V transport relies on the bench (other gas) and Garfield.
- D is only indicative.
- The gain is an average over the illuminated area and the 75 minutes of data. The cosmic spectrum is broader than
  Heed's, which suggests a 20-30 % rms spread of gain across the chamber. We did not map that spread.

## Production insulator (2026-12-14)

The gas gain does not involve the sheet capacitance c′ or the drain time. It involves the pad capture fraction (0.85, the
shipped kernels). The production insulator is thinner, so the pad share of the capacitance rises from 0.882 to about 0.908
(0.90 to 0.92 for the sum rule S(0)/C(0) of the new kernels). The capture does not follow it. The weighting-potential solver
was run on the production insulator on 2026-12-14 (MX17_Geant `design/report/PRODUCTION_INSULATOR_2026-12-14.md`), and the
capture rises by 0.8 % only, from 0.853 to 0.860 (0.850 to 0.875 over the production bracket). The first copper layer under
the pads is 100 µm below them in the production board, where the old model had it 264 µm below, and it takes back most of
the gain. G_A(540 V) is therefore 2.48 × 10⁴ instead of 2.5 × 10⁴, and the number of primary electrons per dedicated pulse is
3.53 × 10⁷ instead of 3.5 × 10⁷. Both are far inside the +35 / −25 % of the budget. The capture is the constant `CAPTURE` of
`ntof_processing/mm_flash/insulator.py`. The numbers in this file keep the imaging fraction 0.85.
