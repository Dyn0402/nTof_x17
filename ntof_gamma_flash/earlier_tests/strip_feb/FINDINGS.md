FEBRUARY 2026 STRIP WAVEFORMS (MGAS, n_TOF digitiser, 1 GS/s) - FINDINGS
strip_feb, 2026-12-05. Code: /home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/earlier_tests/strip_feb/
Figures and caches: /media/ucla/work/nTof_x17/gamma_flash/earlier/strip_feb/


0. THE ANSWER
=============

The February 6 mm data agree with the July/August 30 mm result. The charge that the γ-flash bunch leaves in the
drift gas is not prompt.

- The large deposits start about 40 ns after the first signal of the bunch. They reach half of their full rate
  100-130 ns after it. This delay is the same on two strips read through different electronics (MGAS1 and MGAS4).
  July measured 110 ± 2.5 ns for the same quantity. A delay of 100-130 ns corresponds to neutrons of 55-70 MeV.
- The deposits fill the 6 mm drift gap. The variance profile (deposits only, blind to pickup) is a box of
  394-406 ns width at half height. A deposit made at one instant would give a 349 ns box with our response. Magboltz
  gives a drift time of 350 ns at 1.67 kV/cm in He/C2H6 96.5/3.5. So the drift time is confirmed and the deposition
  time adds about 50 ns of spread.
- The fraction of charge seen in the first 40 ns after the onset is 0.2-3 % on MGAS4 and 0.5-12 % on MGAS1. However,
  this number cannot test the July claim or the 15 % simulation by itself. In a 6 mm gap with a 350 ns drift time,
  even a fully prompt deposition would put only 1.2 % (MGAS4) or 3.3 % (MGAS1) of its charge into the first 40 ns.
  The test is the rise of the drift box, which is delayed (above), and the deconvolution, which gives the following.
- Deconvolved deposition-time fractions (drift box folded in, T = 350 ns ± 15 %):
    q²-weighted (variance, robust to pickup), MGAS4: 1-16 % in 0-50 ns, 37-52 % in 50-400 ns, 6-15 % in
    400-1000 ns, 31-41 % in 1-4 µs.
    charge-weighted (mean minus the every-bunch component), MGAS4: 0 % in 0-50 ns, 57-100 % in 50-400 ns,
    0-22 % in 400-1000 ns, 0-11 % in 1-4 µs. These fits are poor (residual 35-50 % of the signal), so the
    charge-weighted numbers are indicative only.
- Every bunch also carries a deterministic component (the same in every bunch, proportional to the beam intensity).
  Its first peak is as narrow as the single-deposit response (60-90 ns FWHM on MGAS4). Ionisation anywhere in the
  6 mm drift gap would be spread over the 350 ns drift time. So this first peak is not prompt ionisation of the
  drift gas. It is either electronic pickup or charge created at the readout plane. It holds about 5 % of the mean
  pulse charge.
- A flash pulse is made of only a few effective deposits. N_eff = mean²/variance is 5.5 for a dedicated bunch and
  2.1 for a parasitic bunch on MGAS4 (July, 30 mm argon: 43 and 20). One effective deposit is 0.6-1.0 times the mean
  charge of a single isolated pulse seen after the flash. So the flash charge is a handful of deposits of the same
  size as the single pulses that MeV neutrons make later, not thousands of small electron tracks.
- After the flash, single pulses above 3 x threshold fall from 0.076 per bunch per µs at 1.7 µs (0.66 MeV) to
  1e-4 at 18 µs (6 keV) on MGAS4, and their median amplitude falls from 60 mV to 21 mV. This is the behaviour of
  He recoils from neutrons whose energy falls with time of flight.
- No absolute charge, and no gain curve, can be extracted (sections 3 and 4).


1. DATA AND CONFIGURATION
=========================

Only two n_TOF runs with MGAS channels survive as raw data: 223009 (132 files) and 223011 (142 files). The other
MGAS runs (222989-223065) were never processed and their raw files are gone. Run 223049 survives only as 1363 TH1F
files of one channel (MGAS_2) in ~/x17/feb_beam/ntof_daq_data/run223049. No other MGAS data exist on EOS
(tests/ holds only DREAM configurations) or on this machine.

Table 1. Configuration from the logbook (feb26_logbook.txt) and the HV monitor files.

| Item | 223009 + 223011 | 223049 |
|---|---|---|
| Time | 25 Feb 19:24-22:00 and 26 Feb 02:22-06:30 | 28 Feb 14:56-16:34 |
| DREAM run | run_111 | run_131 |
| Gas | He/C2H6 96.5/3.5, flushed since 20 Feb | He/C2H6 96.5/3.5, about 20 h after Ar/CO2 70/30 (run 125) |
| Frame | aluminium | carbon (since 26 Feb) |
| Target | B4C (since 22 Feb) | B4C 2.5 mm |
| Distance target to window | ~20 cm | ~20 cm (moved back from 55 cm before the run) |
| Drift gap, mesh gap | 6 mm, 150 µm (logbook line 998) | same |
| Drift / resist HV | -1000 V / +520 V (519.7 V measured), constant | scan 550 -> 410 V at -1000 V, then 550/540/530 V at -500 V |
| Other detectors | nBLMs installed on the afternoon of 25 Feb | nBLMs removed |
| Strip readout | FEU5 second DREAM cable on a lemo board. Channel 17 -> ntof_daq ch 3 (MGAS4). Channel 51 -> ch 0 (MGAS1), "through amplifier first to integrate at 100 ns (I think?)" | Marco's switch on X2 #16 (DREAM side). What fed MGAS_2 is not recorded. Stephan's circuit was also attached (run 130). The logbook says the switch "induces saturation level signal in all connected strips" (run 133). |

Channel identification. From the data, MGAS4 (ch 3) is the slow, smooth channel (single-pulse FWHM 87-89 ns) and
MGAS1 (ch 0) is the fast one (44-46 ns). So the integrating amplifier is on ch 3, which is the opposite of the
logbook's "(I think?)". MGAS2 and MGAS3 (card 0) show a ~150 ns prompt pulse that is uncorrelated with MGAS1/4. They
are most likely the two nBLMs. This is an inference; the logbook does not name them.

Digitiser settings (MODH bank of 223009/223011): MGAS1 5044 mV full scale (0.0770 mV per count, 100 µs block),
MGAS4 503 mV (0.00768 mV per count, 100 µs block, clips at 454 mV), MGAS2/3 1009 mV (0.0154 mV per count, 30 µs).

The logbook says the NIM crate was off during the night of 25-26 Feb ("run since then took no triggered data").
The MGAS1/4 signals in 223011 have the same pulse shape as in 223009 and 0.7-0.8 times its size (both the flash and
the isolated pulses). So the MGAS amplifiers were working in both runs, but the two runs differ by about 25 % in
size. We pool them for shapes and keep them apart for sizes where it matters.

Time reference. Every bunch is aligned on its PKUP peak (block sample 13342, the same as July's 13341). Bunches are
classed by the ADDH lsaCycle user: dedicated (TOF_26, PKUP median 29041), low (TOF_350E10_26, 13227) and parasitic
(EAST_T9_26, EAST_N_26, 15133). In 223049 the bunch class comes from aligning trigger numbers with the BCT logging
(offset 129, 95 % agreement, perfect from trigger 400 on).


2. DELIVERABLE 1: THE SHAPE OF THE FLASH PULSE (223009 + 223011, 520/1000 V)
=============================================================================

2.1 Electronics response. We take the single-deposit response h(t) from isolated pulses after the flash (s05).

| Channel | FWHM (ns) | narrowest 20 %: FWHM, 10-90 % rise (ns) | other features |
|---|---|---|---|
| MGAS1 | 44-46 | 36-37, 24-25 | reflection bump of 10-18 % at +70 ns, AC undershoot ~ -5 %, τ ~ 0.8 µs |
| MGAS4 | 87-89 | 60-61, 34-37 | bump at +215 ns, AC undershoot ~ -8 %, τ ~ 1-1.5 µs |
| MGAS_2 (223049) | 75 | 55 | - |

Both strip channels are AC coupled. We restore the baseline with a first-order inverse high-pass filter, for
τ = 0.8, 1.5 and 4 µs. The spread over τ is part of every quoted range.

2.2 Absolute timing. The WALL2 scintillator reaches 10 % of its flash peak at -1743 ns and 50 % at -1730 ns after
PKUP. July's walls rise at -1742 to -1737 ns, so the scintillator timing is unchanged. The onset of the strip mean
pulse is -1678 ns on MGAS1 and -1621 ns on MGAS4, 65 and 122 ns after WALL2. July's strip onset was -1724 ns. The two
strips differ from each other by 57 ns, and they run through amplifiers, a lemo board and long cables. So the
absolute strip timing is only known to about ±60 ns, and we use only delays measured within one channel.

2.3 Two components. The mean pulse has two parts.
- A deterministic component, present in every bunch with the same shape. On MGAS4 it is a +75 mV peak at -1565 ns
  (10th percentile of all bunches: 70 mV) and a second maximum about 375 ns later. On MGAS1 it is a bipolar ringing
  (+67 mV at -1640 ns, -38 mV at -1555 ns) and a second maximum about 295 ns later. Its amplitude follows the bunch
  intensity (dedicated about twice parasitic). Its correlation with the PKUP amplitude within a class is 0.02.
- A Poisson component, made of a few large deposits that change from bunch to bunch. We isolate it with the
  variance profile V(t) (variance across bunches at each time, minus the noise variance, with the PKUP-correlated
  part regressed out). V(t) is blind to anything that repeats exactly in every bunch.
The first deterministic peak has the width of a single deposit. Ionisation in the drift gas would be spread over
the 350 ns drift time. Charged particles crossing the gap would also leave about 40 times more charge in the drift
gap than in the 150 µm amplification gap. So the first peak is not prompt ionisation of the gas. It is either
pickup or charge created at the readout plane. In run 223049 the null plateaus (resist <= 510 V, no gain) show
pickup of -24/+15 mV in the readout path, so pickup of this size exists. The second deterministic maximum falls
295-375 ns after the first, close to the 350 ns drift time. Electrons released from the cathode by the flash would
arrive then. A cable reflection could also produce it. These runs have a single drift voltage, so we cannot tell.

2.4 Drift time. Magboltz (s03, He/C2H6 96.5/3.5, 720.8 Torr, 293 K) gives v = 17.1 µm/ns at 1.67 kV/cm (-1000 V)
and 13.0 µm/ns at 0.83 kV/cm (-500 V). For 6 mm this is T = 350 ns and 460 ns. The logbook confirms that the mesh
is at ground and the drift field is V_drift / 6 mm. Two checks agree with T:
- The variance box of MGAS4 is 394-406 ns wide at half height. A deposit made at one instant gives 349 ns with our
  response. The extra 50 ns is the spread in deposition time.
- In 223049 the falling edge of the mean pulse (50 % after the maximum) moves later by +91 ns (540 V) and +58 ns
  (550 V) when the drift voltage goes from -1000 to -500 V. Magboltz predicts +110 ns for the end of the drift box.
  The pulse there is longer than the drift box (FWHM 540-760 ns), so only part of it moves.

2.5 Delay of the deposits (cable-free). Each delay is measured from the onset of the mean pulse of the same channel.

| Quantity | MGAS1 ded / low / par | MGAS4 ded / low / par | July (30 mm Ar) |
|---|---|---|---|
| V(t) reaches 10 % (ns) | 19 ± 8 / 47 ± 20 / 54 ± 21 | 43 ± 4 / 41 ± 11 / 41 ± 8 | - |
| V(t) reaches 50 % (ns) | 121 ± 41 / 100 ± 23 / 115 ± 14 | 104 ± 12 / 118 ± 20 / 129 ± 27 | 110 ± 2.5 (onset -> 50 % of the early plateau of the mean) |
| V 10 -> 50 % rise (ns) | 102 ± 42 / 53 ± 30 / 61 ± 25 | 61 ± 12 / 77 ± 22 / 88 ± 28 | - |
| same rise for deposits made at one instant (ns) | 14 | 23 | - |
| 223049 MGAS_2, onset -> 50 % of the early plateau of the mean (ns) | - | 158-197 (530-550 V, high gain) | 110 ± 2.5 |

The variance rises 2.5-7 times more slowly than it would for deposits made at one instant, and it is half-way up
100-130 ns after the onset. A delay of 104-129 ns corresponds to neutrons of 53-70 MeV deposited on arrival
(L = 19.5 m, 65 ns photon flight time). The 10 % point (41-54 ns) corresponds to about 140-180 MeV.

2.6 Charge fractions. Table 2 gives the observed fractions of the restored mean, after the onset t0 (no
deconvolution), with the July deconvolved numbers for comparison.

Table 2. Observed fractions of the flash pulse (dedicated bunches; low and parasitic agree within 0.02).

| Channel, estimator | 0-40 ns | 40-400 ns | 400-1500 ns | 1.5-13 µs |
|---|---|---|---|---|
| MGAS4, mean, τ 0.8-4 µs | 0.016-0.038 | 0.31-0.53 | 0.40-0.57 | 0.015-0.10 |
| MGAS4, mean minus the every-bunch floor | 0.004-0.013 | 0.30-0.52 | 0.47-0.65 | 0.00-0.045 |
| MGAS4, Poisson variance | 0.002 | 0.34-0.39 | 0.32-0.41 | 0.24-0.28 |
| MGAS1, mean, τ 0.8-4 µs | 0.086-0.126 | 0.39-0.48 | 0.26-0.41 | 0.08-0.18 |
| MGAS1, mean minus the every-bunch floor | 0.032-0.063 | 0.43-0.53 | 0.33-0.47 | 0.04-0.10 |
| MGAS1, Poisson variance | 0.005-0.011 | 0.32-0.51 | 0.28-0.32 | 0.16-0.40 |
| July 30 mm, deconvolved D(t) | 0.002-0.007 (-60 to 50 ns) | 0.70-0.75 (50-400) | 0.12-0.18 (0.4-1.5 µs) | 0.10-0.12 (1.5-18 µs) |

A fully prompt deposition seen through the 350 ns drift box would put only 1.2 % (MGAS4) or 3.3 % (MGAS1) of its
charge in the first 40 ns observed (4.3 % and 2.2 % for the variance). So the observed 0-40 ns fraction alone cannot
exclude a 15 % prompt component. The deconvolution does. We fit D(t) in 20 bins from -100 ns to 4 µs, convolved with
a drift box of length T and the response, by non-negative least squares (s11). Variants: T x 0.85, 1.0, 1.15;
τ = 0.8, 1.5, 4 µs.

Table 3. Deconvolved deposition-time fractions (range over the variants), relative to t0.

| Channel, class, estimator | 0-50 ns | 0-100 ns | 50-400 ns | 400-1000 ns | 1-4 µs | fit residual |
|---|---|---|---|---|---|---|
| MGAS4 ded, variance (q²-weighted) | 0.03-0.10 | 0.18-0.31 | 0.43-0.52 | 0.09-0.15 | 0.31-0.33 | 0.08-0.09 |
| MGAS4 low, variance | 0.03-0.17 | 0.12-0.25 | 0.37-0.48 | 0.06-0.13 | 0.31-0.34 | 0.20-0.22 |
| MGAS4 par, variance | 0.01-0.15 | 0.11-0.20 | 0.38-0.49 | 0.06-0.08 | 0.40-0.41 | 0.22-0.24 |
| MGAS4 ded, mean minus floor | 0.00 | 0.00-0.54 | 0.61-1.00 | 0.00-0.22 | 0.00-0.09 | 0.35-0.51 |
| MGAS1 ded, variance | 0.03-0.18 | 0.19-0.33 | 0.27-0.45 | 0.09-0.11 | 0.33-0.34 | 0.27-0.30 |
| MGAS1 ded, mean minus floor | 0.00-0.25 | 0.00-0.45 | 0.75-1.00 | 0.00-0.15 | 0.00 | 0.79-0.86 |

The variance fit of MGAS4 dedicated is the only good one (residual 8 %), and fig deposition_MGAS4.png shows it.
The q²-weighted deposition has almost nothing before t0 + 50 ns, a sharp maximum at 50-75 ns, and most of the rest
by 400 ns. It also has a late part, 31-41 % at 1-4 µs. The variance weights each deposit by its charge squared, so
this late part is a few large deposits. MeV neutrons on helium make such deposits (an He recoil takes up to 64 % of
the neutron energy). The charge-weighted fits put 57-100 % of the charge in 50-400 ns, in line with July's 70-75 %,
but their residuals are 35-86 %, because the deterministic component is not modelled. We therefore quote them as
consistent with July, not as a measurement.


3. DELIVERABLE 2: CHARGE PER PULSE AGAINST HV, AND THE CAMPBELL DEPOSIT SIZE
============================================================================

3.1 Gain curve (223049, MGAS_2). Table 4 gives the mean charge per bunch in 11.5-16 µs of the window (pC into
50 ohm at the digitiser, minus the null), and the resist supply current (median of each plateau after 60 s).

Table 4. Run 223049.

| Resist / drift (V) | dedicated (pC) | parasitic (pC) | ded/par | resist current (µA) | saturated ded bunches |
|---|---|---|---|---|---|
| 410-510 / 1000 | null: below 40 pC in abs. value, ~17 pC of pickup on average | | | 0.51-0.73 | 0 |
| 520 / 1000 | 35 ± 20 | 33 ± 20 | - | 0.77 | 0 |
| 530 / 1000 | 1602 | 934 | 1.71 | 0.81 | 0 |
| 540 / 1000 | 5509 | 4738 | 1.16 | 1.30 | 0 |
| 550 / 1000 | 5766 | 5809 | 0.99 | 2.31 | 8 % |
| 540 / 500 | 5825 | 5587 | 1.04 | 1.80 | 0 |
| 550 / 500 | 6471 | 6600 | 0.98 | 2.89 | 15 % |

This is not a usable gain curve. The charge rises by a factor of about 45 between 520 and 530 V (an e-fold of
2.6 V), then by 3.4 (dedicated) between 530 and 540 V, then not at all. A Micromegas gain changes by an e-fold of
roughly 10-20 V (July: 12-17 V). The ded/par ratio falls from 1.7 to 1.0, so the chain saturates from 540 V. Several
things changed at the same time as this run, so we cannot name a cause: the gas had been flushing only about 20 h
after Ar/CO2, the carbon frame was new, Marco's switch and Stephan's circuit were on the DREAM side, and the logbook
does not say which strip fed MGAS_2. Within the 530 V plateau the charge per bunch also grew from about 1e6 to
7e6 counts·ns, which suggests the gas was still changing. The 223009/223011 strips at 520 V (flushed gas) give
hundreds of pC per bunch, while MGAS_2 at 520 V in 223049 gives 35 pC. That difference cannot be assigned to the
gas alone.

3.2 Campbell deposit size (223009 + 223011, 520/1000 V, window -1720 to -770 ns after PKUP). q_eff = var/mean is the
effective deposit, and N_eff = mean²/var is the effective number of deposits per bunch. The PKUP-correlated part of
the variance is 0.3-3 % and has been removed.

Table 5. Campbell numbers (charges in pC into 50 ohm at the digitiser, after an amplifier of unknown gain).

| Channel, class | mean (pC) | q_eff (pC) | N_eff | q_eff / mean isolated pulse | July (30 mm Ar, low gain) |
|---|---|---|---|---|---|
| MGAS4 ded | 506 | 92 ± 2 | 5.5 | 0.74 | N_eff 43 (q_eff 2.4 % of the pulse) |
| MGAS4 low | 229 | 128 ± 10 | 1.8 | 1.03 | - |
| MGAS4 par | 233 | 109 ± 8 | 2.1 | 0.88 | N_eff 20 (6.0 %) |
| MGAS1 ded | 131 | 37.5 ± 1.9 | 3.5 | 0.84 | - |
| MGAS1 low | 53 | 34 ± 7 | 1.6 | 0.76 | - |
| MGAS1 par | 58 | 27 ± 2 | 2.2 | 0.60 | - |
| 223049 MGAS_2, 530/1000 V ded / par | 1574 / 892 | 162 / 172 | 9.7 / 5.2 | - | - |

- The deposits are independent. q_eff(ded)/q_eff(par) is 0.84 ± 0.07 on MGAS4 and 1.40 ± 0.13 on MGAS1 (July
  0.90 ×/÷ 1.16).
- The mean pulse scales with intensity. Mean ded/par is 2.17 (MGAS4, with 6 % of dedicated bunches clipped and
  excluded, so this is a lower limit) and 2.24 (MGAS1). The PKUP ratio is 1.92. July found 2.0-2.2 at low gain.
- A dedicated pulse is made of about 5 effective deposits in 6 mm of helium, against 43 in 30 mm of argon.
- One effective deposit is 0.6-1.0 times the mean charge of an isolated after-flash pulse, and 0.3-0.5 times the
  isolated <q²>/<q>.
- In the early window (-1720 to -1480 ns) q_eff of MGAS4 is only 17 pC. The deterministic component raises the mean
  there but not the variance, so this early q_eff is biased low and does not measure a deposit size.
- We cannot give the deposit in electrons, because the amplifier gain and the detector gain are unknown. So we
  cannot compare with July's 2e3-9e3 electrons.


4. DELIVERABLE 3: ABSOLUTE CHARGE
=================================

Not possible. The -10 mV pulser calibration of 27 Feb (pulse sent both directly and through the amplifier, detector
at 55 cm) survives in no file we can find. The gain of the integrating amplifier on MGAS4 and of the amplifier on
MGAS1 is therefore unknown. All charges here are pC into 50 ohm at the digitiser input.


5. DELIVERABLE 4: SINGLE PULSES AFTER THE FLASH
===============================================

We count pulses after the flash in the full-rate 1 ns data (up to 18 µs after the onset) and in the zero-suppressed
blocks (100 µs to 20 ms for MGAS1/4, 18 µs to 20 ms for MGAS2/3). The range 18-100 µs was not extracted for MGAS1/4.
Just above the zero-suppression threshold the late rate is flat in time (~2-3e-3 per bunch per µs), which is noise.
We therefore use 3 x the threshold (69 mV on MGAS1, 53 mV on MGAS4).

Table 6. MGAS4 pulses above 53 mV, per bunch per µs (5010 bunches, all classes).

| Time after onset | E_n (L = 19.5 m) | rate | median amplitude (all pulses > 17.6 mV) |
|---|---|---|---|
| 1.7 µs | 0.66 MeV | 7.6e-2 | 60 mV |
| 2.6 µs | 0.29 MeV | 2.5e-2 | 46 mV |
| 4.9 µs | 80 keV | 4.1e-3 | 27 mV |
| 9.4 µs | 22 keV | 7.9e-4 | 22 mV |
| 18 µs | 6 keV | 1.0e-4 | 23 mV |
| 0.1-0.2 ms | 0.2-0.05 keV | 1.1-1.8e-4 | 20 mV |
| 1-3 ms | 2-0.2 eV | 6-17e-6 | 19 mV |
| 4-8 ms | 0.12-0.03 eV | 0.7-1.1e-5 (a local maximum) | 18 mV |
| 18 ms | 6 meV | 2.6e-7 | 19 mV |

- The rate and the amplitude both fall with the neutron energy from 0.66 MeV to 6 keV. This is what He recoils do,
  since their energy is at most 0.64 E_n and falls below threshold at low E_n.
- MGAS1 shows the same fall to 6 µs (4.6e-2 to 1.2e-3) and almost nothing above 3 x threshold later.
- The late MGAS4 rate has a local maximum at 4-8 ms, which is the thermal region. The data do not tell which
  reaction makes it.
- The rate also depends on the n-He cross section, which has a resonance near 1 MeV, and on the unknown threshold
  in deposited energy. We do not convert the rate into a flux.


6. COMPARISON WITH JULY/AUGUST
==============================

Table 7. Every comparison.

| Quantity | February 2026, 6 mm He/C2H6 | July/August 2026, 30 mm Ar mixtures | Agree? |
|---|---|---|---|
| Strip onset vs PKUP | -1678 (MGAS1), -1621 (MGAS4) ns, ±60 ns cabling | -1724 ± 2 ns | not comparable (cables) |
| Scintillator flash edge vs PKUP | WALL2 10 %: -1743, 50 %: -1730 ns | walls 2 %: -1742 to -1737 ns | yes |
| Onset -> half rise of the deposits | 104-129 ns (MGAS4 V), 100-121 ns (MGAS1 V) | 110 ± 2.5 ns | yes |
| Same, 223049 mean, high gain | 158-197 ns | 110 ns | longer (saturation, different path) |
| Prompt deposition (0-50 ns), deconvolved | 0 (charge, poor fit); 1-17 % (q²-weighted) | 0.2-0.7 % | consistent |
| Deposition 50-400 ns, deconvolved | 57-100 % (charge, poor fit); 37-52 % (q²) | 70-75 % | consistent |
| Late deposition beyond 1 µs | 0-11 % (charge); 31-41 % (q²) | 10-12 % beyond 1.5 µs | consistent; the q² weighting enhances big late recoils |
| Drift time | 350 ns Magboltz; 394-406 ns box width (incl. ~50 ns spread) | 0.8-1 µs fitted | yes for 6 mm |
| Single-deposit response FWHM | 44-46 (MGAS1), 87-89 (MGAS4) ns | 30-31 ns | different electronics |
| N_eff, dedicated / parasitic | 5.5 / 2.1 (MGAS4), 3.5 / 2.2 (MGAS1) | 43 / 20 | fewer deposits in 6 mm He |
| q_eff ded / par | 0.84 ± 0.07 (MGAS4) | 0.90 ×/÷ 1.16 | yes |
| Mean ded / par | 2.17-2.24 (PKUP 1.92) | 2.0-2.2 at low gain | yes |
| Gain e-fold | not measurable (section 3.1) | 12-17 V | - |
| Absolute charge | not possible | not possible | - |


7. WHAT THIS DOES NOT ESTABLISH
===============================

- We do not know what the deterministic every-bunch component is. Its narrow first peak cannot be ionisation of the
  drift gas, but we cannot choose between pickup and charge made at the readout plane. Its second maximum near the
  drift time may be electrons from the cathode or a reflection. If part of it were real charge, it would add up to
  about 5 % of prompt charge to the mean.
- The absolute timing of the strips against PKUP is uncertain by about ±60 ns. All delays are measured within one
  channel, from the onset of its mean pulse. If that onset is pickup produced away from the detector, it does not
  mark the photon arrival, and the delays shift by the unknown difference.
- The charge-weighted deconvolution is poor (residual 35-86 %). Only the q²-weighted (variance) deconvolution fits
  well, and it weights large deposits more. The charge fractions are therefore indicative.
- The drift time uses Magboltz and E = V_drift / 6 mm. A gap error of ±5 % changes T by about ±5 %. The T x 0.85-1.15
  variants cover this.
- There is no absolute charge, no amplifier gain and no detector gain. The deposit size in electrons is unknown.
- Run 223049 does not give a gain curve. Its strip, its readout path and its gas state are not known well enough.
- Each run has one HV setting for MGAS1/4 (520/1000 V). We cannot test how the shape changes with gain or drift field
  on these strips.
- The pulse rates after the flash are not efficiency-corrected and the 18-100 µs range was not extracted for MGAS1/4.
- The two runs differ in signal size by about 25 % (223011 smaller). We do not know why.
- The channel assignments of MGAS2/3 (nBLMs) and of MGAS_2 in 223049 are inferences.


8. SCRIPTS (in /home/dylan/PycharmProjects/nTof_x17/ntof_gamma_flash/earlier_tests/strip_feb/)
==========

| Script | What it does |
|---|---|
| rawio.py | Streams n_TOF raw files from EOS (read-only, xrootd) and parses EVEH/ADDH |
| common.py | Paths, digitiser constants, loaders, TOF -> energy |
| s00_fetch_hv.py | Copies DREAM run_config.json and hv_monitor.csv for runs 105-143 |
| s01_extract_raw.py | Extracts per bunch the PKUP, MGAS1-4, walls and silicons from 223009/223011 into ext/*.npz |
| s02_load_223049.py | Loads the 223049 TH1F files, assigns bunch class (BCT) and HV (run_131) |
| s03_magboltz_heeth.py | Magboltz drift velocity and diffusion in He/C2H6 96.5/3.5 |
| s05_response.py | Single-deposit response from isolated pulses |
| s06_run223049.py | 223049 mean pulse, charge, onset and fractions per plateau, null |
| s07_raw_flash.py | Aligned mean and Poisson-variance profiles per class, 223009+223011 |
| s08_hits.py | Pulse rates and amplitudes after the flash |
| s09_shape.py | Onset, AC restoration and observed fractions (Table 2) |
| s10_campbell.py | q_eff and N_eff (Table 5) |
| s11_deposition.py | Deposition-time deconvolution with the drift box (Table 3) |
| s12_timing.py | WALL2 edge and the cable-free delays (section 2.5) |
| s13_gain_223049.py | 223049 charge and resist current against HV (Table 4) |
| s14_drift_edges.py | 223049 pulse edges at drift -1000 and -500 V (section 2.4) |

Results (small tables, in results/): magboltz_heeth.json, response.json, response_*.npz, flash_223009_223011.npz
and _summary.json, shape_fractions.csv, deposition.csv/.json, timing.json, campbell.json, hits.json,
run223049_plateaus.csv, run223049_null.npz, gain_223049.csv, drift_edges_223049.csv.


9. FIGURES (in /media/ucla/work/nTof_x17/gamma_flash/earlier/strip_feb/fig/)
==========

| Figure | What it shows |
|---|---|
| response.png | Single-deposit responses of MGAS1, MGAS4, MGAS2 and 223049 MGAS_2 |
| flash_MV_MGAS1..4.png | Mean and Poisson variance of the flash pulse per class |
| shape_MGAS1.png, shape_MGAS4.png | Mean, 10th percentile, restored mean and variance after t0 |
| deposition_MGAS1.png, deposition_MGAS4.png | Deconvolution fits and the deposition-time profiles |
| r223049_mean_pulses.png | 223049 mean pulses per plateau and the null |
| gain_223049.png | 223049 charge per bunch and resist current against HV |
| hits_rate.png, hits_amp_vs_t.png | Pulse rates and amplitudes after the flash |
| explore/ | Early exploration plots (onsets, percentiles, AC τ, 223049 examples) |


10. DISK
========

/media/ucla/work/nTof_x17/gamma_flash/earlier/strip_feb/ holds 2.1 GB: ext/ (2.0 GB, the per-bunch extracts, which
s01 rebuilds from EOS), cache/run223049.npz (79 MB), hv/ (31 MB) and fig/. The downloaded raw file was deleted after
extraction. Nothing was written to EOS.
