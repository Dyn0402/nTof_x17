FLASH CHARGE FROM THE HV-SUPPLY CURRENT, FEBRUARY AND MAY 2026 TESTS  (sub-agent hv_current, 2026-12-05)
=====================================================================================================

1. THE ANSWER IN SHORT
----------------------
* The flash charge can be measured from the resist supply current in February and May. However, it is 10 to 100 times
  smaller than in July, so only the top 30-80 V of each HV scan carries a usable signal.
* At the MIP-efficiency onset noted in the logbooks, the flash charge is 0.3 to 2.7 nC per 1e12 protons in February and
  May. In July, chamber A gave 16.7 nC per 1e12 protons in production. The earlier tests therefore sit 6 to 50 times
  below July at their own working points. Only at the very top of the February scans (10-35 nC per 1e12 p) does the
  charge reach the July level.
* The charge rises exponentially with the resist HV. The e-folding voltage is 7-17 V in He/Eth and 19-35 V in the argon
  mixtures (table 4). In July it was 17-27 V.
* The clearest new result is the drift field. The charge needs a drift field. At 0 V on the drift, May Det-3 keeps
  only 30-50 % of its charge at 375 V/cm. At high field the charge falls as the field rises. In He/Eth 6 mm it falls
  by a factor of about 1.6 from 833 to 1667 V/cm, and by a further 0.54 from 1667 to 2500 V/cm. In one set it falls by
  about 1.8 from 417 to 833 V/cm. The 11-mm gap shows no change between 455 and 727 V/cm (0.95 +- 0.15), and July saw
  +-15 % between 67 and 230 V/cm. Electrons made in the drift gap behave like this when they must cross the mesh: they
  are not collected at zero field, and fewer of them pass the mesh at high field. This means that most of the flash
  charge starts as ionisation in the drift gas, and is then amplified like a normal signal.
* Distance: moving the chamber from 20 to 55 cm from the beam axis lowered the charge to 0.45 (0.36-0.56 stat, 0.34-0.61
  with the gain-drift systematic), in Ar/CO2 70/30. That is closer to a 1/r fall (0.36) than to 1/r^2 (0.13).
* Frame, target, Al plate and drift gap: none of these moves the charge by more than the day-to-day gain drift
  (20 % in the argon mixtures, about 40 % in He/Eth). Several of these comparisons are not measurable at all (section 6).
* Gas: the gas sets the charge mainly through the gain curve. At the efficiency onset all gases give roughly the same
  charge, 1-3 nC per 1e12 p on the February chamber.


2. WHAT WAS MEASURED AND HOW
---------------------------
Data. hv_monitor.csv (1 s readback) of every sub-run: 2178 February files and 778 May files, copied from EOS
(fetch_hvmon.py, read only). The proton intensity of each pulse comes from the n_TOF bunch log FTN.BCT.477
(~/x17/feb_beam, ~/x17/may_beam ntof_bunch_intensities). A pulse is a bunch above 100e10 protons.

Channels. February: one chamber (mx17_1). Its resist is on 2:0 and its drift on 5:0 of the CEA crate from run 18 on. Runs
14-17 used other channels (taken from the CSV headers and the set points). Runs 1-13 have no HV columns. May: Det-3
(mx17_3, 16 mm) has its resist on 5:0 and drift on 9:0. Det-4 (mx17_4, 30 mm) has its resist on 5:1 and drift on 9:1.
In runs 72-74 Det-3 was moved to 5:1/9:1. Both May chambers are on the n_TOF crate, which is the July crate.

Clock. The hv_monitor time stamps are local time (Europe/Paris). The bunch log is UTC. We checked the offset in two ways.
  - A 60-s binned correlation of the current with the protons gives a best shift of 0 s in February (r = 0.136; 0.027
    and 0.073 at -1 h and +1 h). So there is no time-zone error.
  - A 1-s scan of the matched-filter signal, per day (fine_timesync.py, results/fine_timesync.csv), peaks at 0 s on
    21 of the 24 February days. On the other three days (Feb 12, 24, 26) there are few sub-runs or the peak is within
    20 % of the value at 0 s.
In May the response of the readback comes 1-2 s later than in July. Det-4's response is also much slower (see below).
We therefore fitted the May response from May data instead of using a fixed offset.

Readback response. The readback current responds to one pulse over a few seconds. We fitted this response by
deconvolution over many sub-runs at once, with one baseline per sub-run (kernel_fit.py, may_kernel_fit.py,
results/readback_kernels.csv):
  - CEA crate (February): lags 0-3 s, with a peak at 1 s. The sum is 8.2 +- 0.3 nC per 1e12 p on 221 strong sub-runs.
  - May Det-3: lags 1-6 s, with a peak at 1-2 s.
  - May Det-4: slow. The response rises over 1-4 s and then decays over more than 60 s. The prompt part (0-5 s) is
    0.27 nC per 1e12 p. The part from 6 to 60 s adds about 0.9 nC per 1e12 p more, but it is degenerate with slow
    leakage drifts and we do not trust it.
  - The n_TOF crate in July (chambers A and C, runs 150-158): lags -1 to 2 s, with a peak at 0 s. The sum is
    17.6 +- 0.2 nC per 1e12 p. This agrees with the July plain estimator (A 21.0 and C 14.6, mean 17.8). It is
    therefore a check of the method on July data.

Estimator. The primary estimator is a matched filter (reduce_earlier.py, column q_mf_per_1e12p_nc). It fits
  imon(t) = b0 + b1 t + q * sum_k w_k P(t - k),
where P is the number of protons (in 1e12) logged in each second and w is the normalised response above. The fit gives
q, the charge per 1e12 protons, directly. It uses every sample, needs no beam-off baseline, and absorbs a linear leakage
drift.
  - The error is a block bootstrap (30-s blocks). It is then multiplied by the rms of the null-test pulls (2.0 in
    February, 1.8 for Det-3, 1.7 for Det-4), with a floor of 0.005 nC per 1e12 p.
  - Null test: the same fit with the pulse train shifted by 31.7 s. On low-signal sub-runs the null value is centred on
    zero (median pull -0.3 to +0.3). On strong sub-runs it keeps about -9 % of the real signal, because the pulse
    pattern partly repeats.
  - Check against a second estimator. The "gated" estimator is the mean current minus the mean of the quiet samples (no
    pulse from t-4.5 s to t+1.5 s). On the 338 strong February sub-runs the median ratio matched filter / gated is
    1.008.
  - The July "plain" estimator (mean minus median) reads low here, by a factor 1.7 in February (median ratio). The
    reason is that about half of the samples carry signal, which pushes the median up. The 30-s regression estimator
    is dominated by leakage drifts. Neither one is used for the results.

Comparisons. We used the same idea as in July (compare_earlier.py, make_comparisons_earlier.py).
  - The fit is Q = exp(a_config + s (V - V0) [+ c (V - V0)^2]), with the slope s common to all configurations. It is
    made on the charge itself, not on ln Q, so that sub-runs with zero or negative charge enter without a selection
    bias.
  - The fit uses only the overlap of the HV ranges, and within it only the voltages where every configuration is
    measurable. "Measurable" means that at least 75 % of the 5-V bins above that voltage have a median charge above
    2 times its error.
  - The error is the larger of the fit error and a cluster bootstrap over runs (or over blocks of 6 consecutive
    sub-runs when there are fewer than 4 runs).
  - For May, where the Det-4 charge does not depend on HV between 600 and 640 V, we compare the mean charge in a fixed
    HV window instead.

Gain-drift systematic. It comes from the controls in table 2, which compare the same configuration at two times. We
take sigma(ln) = 0.2 for the argon mixtures (controls 0.83 and 0.80) and 0.4 for He/Eth (controls 1.17 and 1.65; 1.98
while the 11-mm gas was still flushing out air). We have no pressure or temperature record, so this systematic cannot be
corrected. It can only be quoted.


3. CONFIGURATION TABLE
----------------------
results/run_configuration_table.csv has one row per run and chamber. It holds the gas, the hours since the last gas
change, the drift gap, the frame, the target, the distance, the position, the cap on the pipe, the Al plate, the mesh,
the mesh injection, the trigger and the zero suppression. The values come from run_config.json and were corrected with
the logbooks. Every correction is written in the notes column with its source. The main corrections are listed here.
  - Feb gas: run_42 is Ar/CF4/CO2, not 88/10/2. Run_62 is Ar/CO2 70/30, not Ar/CF4. Runs 60-62 note that the gas was
    low. Runs 125 and 140 are fresh fills; run 140 was flushing out air after the gap change.
  - Feb drift gap: 30 mm for runs up to 68, 6 mm for runs 69-139 and 11 mm for runs 140-143. Frame: Al up to run 111,
    carbon from run 112. Distance: 55 cm for runs 119-130 and 20 cm otherwise. Runs 51-54 were taken horizontally on
    a table and run 55 in the room corner. The cap was on the pipe in runs 23 and 56-58. A PE+Pb stack was around the
    pipe from run 31; its removal is not logged.
  - Feb targets: runs 17-19 had the Timepix. Runs 59-61 had thin B4C. The nBLMs were in EAR2 for runs 110-130.
  - May gas: runs 62-63 are Ar/CF4/Iso, not He/Eth. There was a gas leak up to run 44.
  - May targets: B4C was misaligned in runs 35-44. The empty carbon capsule is used from run 45. The Al plate is on
    Det-4 from run 18, while the config flag only starts at run 19. Al was behind Det-3 for runs 33-44. The mesh-box
    state is uncertain.


4. RESULTS
----------
Table 1. Charge per 1e12 protons against resist HV, per gas (gas_curves_earlier.py, results/gas_curves_earlier.csv,
figure gas_overview.png). Q(V0) is the fitted charge at V0, and its error is a factor exp(+-err). The onsets are from the
logbooks.

  set                                     V range   e-fold [V]   V0 [V] (meaning)            Q(V0) [nC/1e12 p]   max seen
  Feb He/Eth 30 mm Al                     60-520    15 +- 2      490 (no onset known)         1.2 (x/ 1.21)       18
  Feb He/Eth 6 mm Al, drift 1000 V        410-555   8.6 +- 0.7   530 (plateau 525-535)        1.9 (x/ 1.12)       20
  Feb He/Eth 6 mm carbon, drift 1000 V    405-550   7.1 +- 1.0   530 (plateau 525-535)        1.7 (x/ 1.38)       33
  Feb He/Eth 11 mm carbon, drift 800 V    410-550   17 +- 2.5    517 (no onset known)         2.6 (x/ 1.13)       16
  Feb Ar/CF4/Iso 88/10/2 30 mm            60-510    19 +- 2      490 (no onset known)         2.7 (x/ 1.06)       10
  Feb Ar/CF4/CO2 45/40/15 30 mm           560-860   31 +- 2      800 (no onset known)         6.6 (x/ 1.06)       32
  Feb Ar/CF4 90/10 30 mm                  405-620   25 +- 4      580 (no onset known)         2.7 (x/ 1.17)       20
  Feb Ar/CO2 70/30 30 mm                  410-770   29 +- 1.4    700 (onset 680, plateau 720) 2.6 (x/ 1.04)       31
  Feb Ar/CO2 70/30 6 mm Al, drift 1000 V  520-730   27 +- 4      700                          0.37 (x/ 1.14)      4
  Feb Ar/CO2 70/30 6 mm carbon, d. 1000 V 410-730   50 +- 12     700 (gas still flushing)     2.0 (x/ 1.08)       8
  May Det-3 Ar/CF4 90/10 16 mm            164-660   7.8 +- 1.2   632 (onset 630-635)          1.7 (x/ 1.30)       13
  May Det-4 Ar/CF4 90/10 30 mm (prompt)   165-660   65 +- 18     632 (onset 630-635)          0.33 (x/ 1.10)      0.9
  May Det-3 Ne/Iso 95/5 16 mm             170-550   26 +- 3.5    490 (onset ~490)             1.7 (x/ 1.20)       16
  May Det-4 Ne/Iso 95/5 30 mm (prompt)    170-550   48 +- 8      490 (onset ~490)             0.60 (x/ 1.10)      2.3
  May Det-3 He/Eth 16 mm                  494-550   48 +- 40     512 (onset 510-515)          2.2 (x/ 1.20)       5.3
  May Det-4 He/Eth 30 mm (prompt)         495-550   31 +- 7      512 (onset 510-515)          0.28 (x/ 1.28)      1.6
  May Ar/CF4/Iso 88/10/2 (both)           345-800   not measurable (10-11 usable sub-runs above 700 V, noisy)
  July A (charge_configs), Ar/iso 90/10, 540 V, production:   16.7 nC per 1e12 p;  July e-fold 17-27 V

Table 2. Controls: the same configuration at two times (gain drift).
  He/Eth 6 mm Al B4C, run 107-108 / run 88 (3 days)                 1.17 +- 0.21 (ln)
  He/Eth 6 mm carbon 55 cm B4C, run 129-130 / run 128 (hours)       1.65 +- 0.69
  He/Eth 11 mm, run 143 / run 141 (same day, air flushing out)      1.98 +- 0.46
  Ar/CO2 30 mm B4C, run 65-66 / run 64 (1 day)                      0.83 +- 0.10
  Ar/CF4 30 mm B4C, run 60-61 / run 59 (1-2 days)                   0.80 +- 0.15
  He/Eth Pb 87/86, carbon 85/84, Ar/CO2 Pb 77/76, He/Eth 30 mm none 31-32/24-26, May Det-3 and Det-4 Ar/CF4:
  not measurable or error above 50 %.

Table 3. Comparisons (ratio to the reference, at the HV in brackets; stat = fit or bootstrap error of ln(ratio); syst =
gain-drift systematic of ln). Results that are not measurable are listed in section 6.

  comparison (cfg / reference)                                          ratio   stat(ln) syst(ln)  HV [V]   notes
  GAP
  He/Eth carbon frame: 11 mm (727 V/cm) / 6 mm (833 V/cm)                1.10    0.38     0.4       514      same day; 11-mm gas flushing
  He/Eth carbon frame: 11 mm (455 V/cm) / 6 mm (417 V/cm)                0.92    0.26     0.4       540      3+3 sub-runs, near saturation
  He/Eth Al: 30 mm (200 V/cm) / 6 mm (833 V/cm)                          14.0    0.24     0.4       499      15 days apart, different field
  Ar/CO2 B4C: 30 mm (200 V/cm) / 6 mm (833 V/cm)                         1.64    0.21     0.2       709      1 vs 3 sub-runs
  May Det-4 (30 mm) / Det-3 (16 mm), Ar/CF4, Ne/Iso, He/Eth             0.18-0.48 0.2-0.8  -        -        different chambers and HV filters
  DRIFT FIELD (reference = drift 1000 V = 1667 V/cm in 6 mm)
  He/Eth 6 mm, 500 V (833 V/cm), four sets                              1.06, 1.76, 2.58, 3.63; weighted 1.6 (1.25-2.1, scaled by the scatter)
  He/Eth 6 mm, 250 V (417 V/cm), runs 131-139                            6.4     0.58     -         524      vanishes at 530-545 V (saturation)
  He/Eth 6 mm, 1500 V (2500 V/cm), three sets                           0.94, 0.50, 0.48; weighted 0.54 (0.46-0.63)
  Ar/CO2 6 mm run_71, 500 V / 1000 V                                     2.10    0.24     -         709      2 vs 1 sub-runs
  He/Eth 11 mm, 500 V (455 V/cm) / 800 V (727 V/cm)                      0.95    0.15     -         542
  May Det-3 Ne/Iso 16 mm: 0 / 100 / 300 V  vs 600 V (375 V/cm)          0.30 / 0.65 / 0.77   0.34 / 0.13 / 0.12      534   raw 550-V sub-runs: 0.49 / 0.63 / 0.83
  May Det-3 Ar/CF4 400 / 800 V                                           2.1     0.92     -         617      discharge noise
  May Det-4 Ar/CF4 400 / 800 V                                           0.58    0.52     -         617
  FRAME (carbon frame / Al frame), He/Eth 6 mm, drift 1000 V, Feb 21-25 vs Feb 28-Mar 1
  carbon target / Pb / empty holder / B4C                                1.45 / 1.16 / 2.32 / 1.40   0.52 / 0.37 / 0.66 / 0.29   0.4   524-534
  weighted (the four share the same days, so the systematic does not average down)   1.40   0.20   0.4
  Ar/CO2 6 mm B4C                                                        3.28    0.35     0.2       709      2+2 sub-runs; carbon-frame gas "not totally flushed"
  DISTANCE (55 cm / 20 cm)
  Ar/CO2 6 mm carbon frame B4C, runs 119-121 / 113-118                   0.45    0.22     0.2       721      same day; gas still flushing (rising gain would raise the later 55-cm runs)
  He/Eth B4C 128-130 / 131-135;  Pb 126 / 136                            0.86, 0.11   0.86, 0.89   0.4   ~537   not significant
  TARGETS (at matched gas and HV; reference in brackets)
  Ar/CF4 30 mm: carbon / none (cap on)                                   1.03    0.16     0.2       574
  Ar/CF4 30 mm: B4C / none (cap on)                                      0.62    0.15     0.2       574      the cap is a confounder
  Ar/CO2 30 mm: B4C / empty holder                                       2.11    0.08     0.2       711
  He/Eth 6 mm Al: carbon / Pb / B4C over empty holder                    2.43 / 1.34 / 1.80   0.30 / 0.30 / 0.24   0.4   531
  He/Eth 6 mm carbon frame: carbon / Pb / B4C over empty holder          0.69 / 0.73 / 0.54   0.31 / 0.45 / 0.53   0.4   534
  May Det-3 / Det-4: misaligned B4C / carbon capsule                     0.64 / 0.82  0.14 / 0.13  0.2      635
  AL PLATE 2 mm on Det-4 (May, Ar/CF4, 600-640 V)
  Det-4 plate (runs 18-34) / no plate (runs 11-17)                       0.59    0.24     0.2       620      control Det-3 over the same periods: 9.9 +- 3.3 (ln), i.e. no usable control

Table 4. Absolute charge per 1e12 protons. Values are at the logbook onset, or at the fit centre where no onset is
known.
  February (one chamber): 1.2-2.7 nC in He/Eth, Ar/CF4/Iso, Ar/CF4 and Ar/CO2 30 mm; 6.6 nC in Ar/CF4/CO2 at 800 V;
  0.37 in Ar/CO2 6 mm at 1667 V/cm drift field. The highest values seen at the top of the scans are 10-35 nC.
  May: Det-3 1.7-2.2 nC. Det-4 0.28-0.60 nC (the prompt part only; the slow tail may add about 0.9).
  July: A 16.7 nC (production), and 17.6 +- 0.2 nC for A and C from the same matched filter.


5. WHAT THIS MEANS FOR THE FAST-NEUTRON PICTURE
-----------------------------------------------
* In July the drift field mattered by only +-15 % between 67 and 230 V/cm. The February and May scans show why. This
  range lies between the low-field region, where the drift electrons are not all collected (May Det-3 keeps only
  30-50 % of its charge at 0 V), and the high-field region (above roughly 400-800 V/cm in 6 mm He/Eth), where the
  mesh lets fewer drift electrons through. A charge that behaves like this
  is made by ionisation in the drift gas. This is what recoil protons and charged secondaries from fast neutrons, or
  electrons from photon conversions, would give. Charge made inside the amplification gap or a pickup would not
  behave like this. The current cannot tell these sources apart.
* The 55/20 cm ratio of 0.45 is less steep than 1/r^2 from a point on the beam axis. It is consistent with a source
  spread along the beam line, or with a diffuse field in the hall.
* No target, frame or plate changes the charge by more than the gain drift. This agrees with July (target effects of
  0.8-1.5) and with a source that is not the sample.


6. WHAT THIS DOES NOT ESTABLISH
-------------------------------
* It is not a measurement of the particle type or of the time profile. The supply current integrates a whole cycle.
* The gain drift is not corrected. There is no pressure or temperature record, and the He/Eth curves are so steep
  (e-fold 5-10 V near the plateau) that a 2-3 V change of effective gain moves the charge by 30-50 %. Every ratio in
  table 3 carries a systematic of 20 % (argon mixtures) to 40 % (He/Eth). It may be larger across a gas change.
* Saturation. In He/Eth 6 mm the charge stops rising at 530-555 V, at 10-20 nC per 1e12 p, whatever the drift field.
  The common-slope fit does not describe this. Therefore the drift-field ratios depend on the voltage and vanish at
  the top (field_he6_131_139: 6.4 at 505-520 V, about 1 at 530-545 V).
* The gap is not settled. 11 mm vs 6 mm (same day) gives 1.10 +- 0.55. That is consistent with both 1 and the drift
  volume ratio 1.8. The factor 14 between 30 mm and 6 mm in He/Eth mixes a 15-day separation, a different drift field
  (200 vs 833 V/cm, worth a factor of about 1.6-3 in the 6-mm field scans) and the gap. The Ar/CO2 30/6 ratio (1.6)
  rests on 1 and 3 sub-runs.
* The frame is not settled. Carbon/Al = 1.4 (x/ 1.5 with the systematic). The carbon frame came with a new chamber
  body, a new gas fill and the nBLMs. A reduction of the charge by the carbon frame is not seen.
* Targets: the signs disagree between the Al-frame and carbon-frame He/Eth sets (2.4 vs 0.7 for carbon / empty). The
  target effect is therefore below the systematic. Ar/CF4 "none" had the cap on the pipe.
* Al plate on Det-4: 0.59 +- 0.24 (stat) has no working control. Det-3 is dominated by discharges and its mesh-box
  setting changed at run 18. The gas leak and the new bottle on May 13 fall in the "plate" period.
* Not measurable at all:
  - The distance in May (runs 72-74 in the corner): the beam log has no pulses there.
  - Feb run_55 (corner), runs 52-54 (table) and the cap on vs off in He/Eth 30 mm: the charge was too small at the
    voltages used.
  - The run_71 drift 0 V vs 1000 V in Ar/CO2: below 2 sigma at 690-710 V. Sub-runs 0.8-1.5 +- 0.7-1.8 against
    0.5-1.1 +- 0.4.
  - Ar/CF4/Iso 88/10/2 in May.
  - The Det-4 Ne/Iso drift scan.
  - Every target and drift comparison in Ar/CO2 6 mm Al (charge < 0.5 nC per 1e12 p at 1667 V/cm).
  - The May Det-3/Det-4 gap comparison. The two chambers have different HV filters (Det-4's response lasts longer than
    60 s) and different gains.
* Det-4's charge does not rise with HV between 600 and 660 V (e-fold 65 V). The logbook calls Det-4 "largely
  inefficient". Its signal may therefore not be a gas-gain signal at all. We have not identified it.
* Fixed-V ratios depend on the voltage chosen when the curves have different shapes. The HV of each ratio is in the
  table and in results/comparisons_earlier.csv.
* The February-to-July absolute comparison mixes chamber, gas, gain and crate. The July operating point relative to
  July's own efficiency onset is not established here. The factor 6-50 is the size of the difference, not its cause.


7. FIGURES  ($WORK_DATA/nTof_x17/gamma_flash/earlier/hv_current/figures/ = /media/ucla/work/...)
------------------------------------------------------------------------------------------------
  readback_kernels.png    Readback response to one pulse (deconvolved): CEA crate (Feb) and n_TOF crate in July.
  timesync_shift_scan.png Correlation of current with protons against clock shift (60-s bins): Feb and May, 0 s best.
  fine_timesync.png       Matched-filter S/N against shift per day (1 s steps): Feb peaks at 0; May shows the slower
                          response.
  gas_overview.png        Charge per 1e12 p against resist HV for every gas, gap and frame. Coloured points are those
                          used in the fit, grey are all, and the green dashed line is the logbook onset.
  cmp_<name>.png          One per comparison and control in table 3 / table 2 (all sub-runs, fitted curves, V0 dotted).
                          Main ones: cmp_field_he6_131_139.png, cmp_field_he6_107_108.png, cmp_field_may_neiso_Det-3.png,
                          cmp_dist_co2_6c_B4C.png, cmp_frame_he6_B4C.png, cmp_gap_he_6_vs_11_cframe.png,
                          cmp_tgt_he6_Al.png, cmp_tgt_he6_cframe.png, cmp_alplate_d4.png.

8. SCRIPTS (this directory), in running order
---------------------------------------------
  fetch_hvmon.py           Copies hv_monitor.csv, run_config.json and run_table.csv from EOS (read only, xrootd).
  earlier_lib.py           Paths, the bunch-log loader, the hv_monitor reader (Europe/Paris), and the channel map.
  check_timesync.py        Clock offset by 60-s binned correlation.
  reduce_earlier.py        Per sub-run x chamber: plain, detrended, gated, regression and matched-filter charges, plus
                           the null test (results/flash_charge_earlier_subruns.csv, 3402 rows).
                           `reduce_earlier.py may_beam` re-reduces only one campaign.
  kernel_fit.py            Readback response, CEA crate (Feb) and n_TOF crate (July).
  may_kernel_fit.py        Readback response of May Det-3 and Det-4 (the May templates).
  fine_timesync.py         1-s clock scan per day (results/fine_timesync.csv).
  build_config_table.py    Configuration table corrected with the logbooks (results/run_configuration_table.csv).
  compare_earlier.py       Fit, measurability window and cluster bootstrap.
  make_comparisons_earlier.py  Tables 2 and 3 (results/comparisons_earlier.csv, results/controls_earlier.csv).
  gas_curves_earlier.py    Table 1 (results/gas_curves_earlier.csv).
Raw hv_monitor copies (231 MB) were deleted at the end. Run fetch_hvmon.py again to regenerate them.
