# Where the EAR2 beam data come from, and what can check them (2026-12-30)

**Our beam file is a calculation, not a measurement.** Only parts of it have been compared with measurements.

| Piece | Origin | Measured? |
|---|---|---|
| Neutrons leaving the target | n_TOF phase-4 FLUKA simulation (files of October 2025, J.A. Pavón-Rodríguez) | no |
| Way through the collimators | our copy of n_TOF's optical transport code (Vlachoudis, Ogallar, Sabaté-Gilarte, Tsinganis), collimator list `ear2_july2021.inp` (straight, no misalignment) | no |
| Number of neutrons against energy | `Final_evaluated_flux_Phase4_EAR2.root` | yes, 2021 (SiMon2, MGAS, PPACMon), arXiv:2505.00042 |
| Shape and width of the beam | compared with PPACMon at 19.95 m; the share inside discs of 1.5–4 cm agrees to about 2 % | yes, 2021 |
| Place of the beam centre, fast against slow | simulation | only roughly (PPACMon Fig. 11: −1.5, −1.1 mm; spatial resolution 1.5 mm; the paper calls its Y the proton direction, but not how the detector was mounted in the hall) |

## Other measurements of the beam

| Measurement | When | Use for us | Who |
|---|---|---|---|
| **Timepix3 neutron camera, INTC-P-630** | 2022 | **Best check.** Slow (0.01–100 eV) and fast (1–10 MeV) images; the detector place is surveyed. In December 2022 the profiles were not analysed yet. No later publication found | M. Bacak; J.A. Pavón-Rodríguez; survey: "Dirk" (slide 19) |
| **TimepixQuad, two sensors (L07 lower, C05 upper)** | 2021 | Images above 1 MeV. **Shape compared with our beam on 2027-01-02: agrees** (`timepix2021/report.html`). The sensors (28 mm) cut the beam; heights, survey and raw images are not in the slides | shown by F. Murtas (died 2022); ask M. Bacak who has the data |
| PPACMon | 2021 | Event file behind Figs. 10–12; which way its X and Y pointed in the hall | **A. Manna has the ROOT file**; M. Sabaté-Gilarte (corresponding author), J.A. Pavón-Rodríguez |
| SiMon2D, 16 × 16 silicon strips of 3 mm in the beam line | tested 2014; use since then not known | slow neutrons only; can be moved into the beam | INFN-LNS: S. Amaducci, L. Cosentino, P. Finocchiaro (arXiv:1506.02305) |
| Photonic Science camera | 2015–2017 | old target; the published profile is for the big collimator, not split in energy | F. Mingrone et al., arXiv:1905.00491 |
| Gafchromic films | per experiment | place of the whole beam; no energy. Not known if one was taken for us | arXiv:2212.05128 is an example; our local contact |

Slides: [TimepixQuad, November 2021](https://indico.cern.ch/event/1084557/contributions/4614434/attachments/2353484/4015488/nToF%20November%202021.pdf) (p. 6–9),
[A. Manna, PPAC](https://indico.cern.ch/event/1279454/contributions/5408062/) (26 May 2023, needs a CERN login; read 2027-01-02),
[INTC June 2022](https://indico.cern.ch/event/1162031/contributions/4880531/attachments/2444962/4231442/20220622_INTC_Imaging_MB.pdf) (p. 17: "slow and fast neutrons follow a slightly different path", simulated),
[collaboration meeting December 2022](https://indico.cern.ch/event/1168514/contributions/5152799/attachments/2566680/4425144/20221213_Imaging_MB.pdf) (p. 19: the data).

## What our file predicts for the camera

At 19.65 m, 1–10 MeV minus 0.01–100 eV: (−1.6, −0.6) mm in the FLUKA axes, which is 0.5 mm to the north and 1.6 mm to the east in the hall. If the old axes were right, it would be 1.6 mm to the south and 0.6 mm to the west.
For 14–100 MeV, which makes the ¹²B, the shift is 3.8 mm. The camera does not cover this band, so it checks the direction and the smaller shift only.

## Advice from n_TOF (M. Bacak, 2027-01-02)

- The optical transport code is the best tool for the profile and good enough for estimates. This is the code that `optical_transport.py` follows. It is also the only way to get the beam at any height.
- The measured profile is the PPAC of the 2021 commissioning, at one height only.
- Particle simulations of the EAR2 collimation are being made by A. Allannavar and A. Casanovas, for backgrounds and not for the profile.

**The PPAC images have the shape and orientation of our beam, and its width for slow neutrons; at 1–10 MeV they are about 10 % wider** (checked 2027-01-02 on the slides of A. Manna). Their x and y are the x and z of our beam file, and their compass
agrees with the hall turned by 141.84°. **Open: the distance between the slow and the fast centre.** The slides do not agree with the model there, but they use two foils whose relative place we do not know.
The slides are internal, so the numbers are not in this repo: `$WORK_DATA/ntof_pass2/holistic7/ppac2021/report.html`, made with `ppac2021/digitise.py`.
