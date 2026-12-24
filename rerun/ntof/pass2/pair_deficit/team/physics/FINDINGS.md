# physics: is Geant4's true pair rate r2 right?

(Numbers in chamber A / C order unless stated. "Capture" = neutron capture in the library, "12B" = beta decay of boron-12 made in the capsule's CFRP.)

## Answer
Geant4's r2 is too high for captures by a moderate amount, x0.77 +- 0.07, because Geant4's aluminium gamma cascade is wrong.
It cannot be wrong by five. The factor of five appears because the late data (>= 25 ms) are not captures. They are mostly 12B electrons
(clock: data, control; energy: trigger, control), which the library (neutrons of 1 meV to 2 eV) cannot contain. I add the absolute yield and the second-track fraction of 12B.

## Established
1. **No biasing or weights.** The he055e49 library is analog: no --bias option, no biasWrapper process, weight = 1 in the 3,000,000 events checked. One neutron and at most one capture per event. Factor x1.00.
   The "biased capture" of the brief belongs to another set (neutrons_thermal_bias1e5_2cm_nose).
2. **r2 reproduced**: 3.88+-0.19 / 3.68+-0.18 %, four arms 3.81+-0.09 %. 81 % is e+e- of one gamma, 12 % an electron and its own delta ray, 7 % other. 93 % of the e+e- have a 7.72 MeV gamma.
   Conversion place: capsule Al 43 %, CFRP 30 %, cathode Cu 11 %, air 7 %.
3. **Definitions matter little**: events instead of pairs x0.98; outward leptons only x0.97; without delta rays x0.87; gap depth 5 to 24 mm 3.95 to 3.79 %. The angle cut matters (|tan| < 0.3 / 0.5 / 1.0: 1.74 / 3.81 / 7.15 %) and so does the trigger (without it 1.99 %).
4. **Geant4's Al cascade is wrong.** The 7.72 MeV gamma is emitted in 66 % of captures. Evaluated: 21.3 % (IAEA, 0.0493 b of 0.231 b) or 26.8 %. Cause (11.2.1 source): lines are sampled as independent Poisson numbers, and an event with 0 or 1 gamma (39.7 %) gets one gamma of the full Q value.
   Seen in the library as conversions at 7.725 : 7.726 MeV = 975 : 666. It also makes false coincidences of the ground-state gamma with other gammas.
   Effect: r2 of captures x0.77+-0.07, tracked triggers per Al capture x0.56-0.63, triggers per Al capture x0.64.
5. **12B second-track fraction, true level**: 0.65+-0.03 % at wall 0.6 MIP and plastic 3.2 MeV (381 of 58,578), 0.74+-0.03 % at 0.5/0.5 MIP. It is the electron's own delta ray (569 of 571 pairs).

## Supported, with a limited precision
6. **Absolute 12B yield**: 860 per nominal pulse in the CFRP (n_TOF's own integral sigma/E dE = 36+-5 mb, arXiv:1408.6652; Ph4 flux; 0.66 g/cm2 of carbon) x 10.5-14.2 % triggers per decay = 91-122 triggers per pulse. Data 88 per bunch. Error +-35 %, the mean bunch intensity is not folded in.
7. **Independent r2 for captures** (XCOM, Klein-Nishina, Highland; no Geant4 table): one-gamma e+e- 2.2-2.8 % with Geant4's yields against 3.16 % in the library; singles per capture agree to 3 %. My prediction made before (2.5-3.8 % with evaluated yields) failed: I found 1.3-1.7 %, which led to point 4 and to a low-energy cut-off of my own that I removed.
   The calculation tests Geant4 at the 30-40 % level only.
8. **The late fraction from 12B electrons alone** (Geant4 12B electrons, digitised, pass-2 reconstruction, the data's cuts): own delta rays 0.32+-0.03 / 0.33+-0.04 %, + close fakes 0.05 / 0.02 = **0.37+-0.04 / 0.35+-0.04 % predicted against f_12B = 0.43+-0.01 / 0.385+-0.013 % measured**, data/prediction x1.16+-0.13 / x1.10+-0.13.
   With reco's real/digitised efficiency (0.96 / 0.84) it is x1.20+-0.15 / x1.30+-0.19.
   Limit: the close fakes come from the 30,000-event sample (7 and 3 events), not from my run. My one-electron events have 1 of 250 with two tracks in each chamber; used literally the prediction is 0.75+-0.43 / 0.78+-0.46 %, which tests nothing.
   Before the last cut those second tracks sit at repeated positions of the re-used noise triggers. A constant noise contribution of 0.05-0.1 % is therefore neither shown nor excluded.


## Refuted
- Biasing or weights; definitions; captures away from the capsule (r2 = 2.63+-0.28 %, and 7 % of the tracked triggers); Geant4's conversion or transport wrong by five.

## Not decided
- After the cascade correction, the absolute capture trigger rate of the data (data: x1.2-1.45 of the uncorrected Geant4 at 12-25 ms) is ~2 times Geant4. Captures in the 40.6 kg of Al mechanics, which are absent from the library, would act in this direction. Not tested.
- Which evaluation of the 7.72 MeV intensity is right (21.3 or 26.8 %): r2 changes by x1.05.
- How many of the two-gamma pairs are real: +-0.06 on the factor 0.77.

## What would change my mind
- A late clock that is not 29.1 ms, or late electrons that end at 7.5 MeV. - A fast-neutron flux at EAR2 (14-100 MeV) lower than the Ph4 evaluation by three or more.
- For the lead: a condor job is needed to repeat the library with a correct cascade (evaluated lines with energy conservation, e.g. photon evaporation instead of the NDL photon data) and with --mechanics. A second, small sample should start 12B electrons from the CFRP. Local runs were enough for the factors above.

## Scripts (/media/ucla/work/ntof_pass2/pair5/team/physics/)
load.py, breakdown.py (r2 by definition and origin) | ndl.py, dbg.py, src_G4NeutronHPCaptureFS.cc, PhotonDist.cc (cascade) | indep.py, xcom_*.txt (independent r2) | g4/run.sh, reduce.py, quote.py, cascade.py (Geant4 hard line, correction) |
boron_yield.py, g4/runb.sh, delta_sep.py (12B yield and deltas) | steps_b12.py, digi_b12.py, eff_b12.py (12B through the pass-2 chain).
The beta source is a private copy of MX17_Full_Geant in /tmp/phys_g4 (only GenerateGammaLines changed: environment variable BETA_Q); /tmp does not survive a reboot. The local ROOT files in g4/ (~10 GB) can be deleted.
