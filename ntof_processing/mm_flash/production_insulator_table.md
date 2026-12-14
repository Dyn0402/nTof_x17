| group | quantity | depends on | shipped | prod. smallest c' | prod. central | prod. largest c' |
|---|---|---|---|---|---|---|
| stack | effective insulator thickness d_eff (um) | c' | 70.5 | 58.0 | 53.0 | 44.2 |
| stack | c' (uF/m2) | c' | 0.4985 | 0.5936 | 0.6437 | 0.7608 |
| stack | c' relative to shipped | c' | 1.000 | 1.191 | 1.291 | 1.526 |
| stack | pad share of c', (eps/d_eff)/(1/g + eps/d_eff) = S(0)/C(0) of a continuous sheet | capture | 0.882 | 0.901 | 0.908 | 0.922 |
| diffusion | sheet diffusivity D = 1/(rho_s c') (m2/s), data fix it | D | 1.003 | 1.003 | 1.003 | 1.003 |
| diffusion | drain time tau = L^2/(pi^2 D) (ms) | D | 17.1 | 17.1 | 17.1 | 17.1 |
| diffusion | spread in the 9 us flash window sqrt(2 D t) (mm) | D | 4.25 | 4.25 | 4.25 | 4.25 |
| diffusion | image-return current Q/tau at 700/540 V (nA) | D | 31.6 | 31.6 | 31.6 | 31.6 |
| diffusion | sheet resistance rho_s = 1/(D c'), central (MOhm/sq) | rho_s | 2.00 | 1.68 | 1.55 | 1.31 |
| diffusion | rho_s band from the charge spread (MOhm/sq) | rho_s | 1.42-2.56 | 1.19-2.15 | 1.10-1.98 | 0.93-1.68 |
| diffusion | resistance of one strip rho_s L/w, w = 550 um (GOhm) | rho_s | 1.50 | 1.26 | 1.16 | 0.98 |
| diffusion | ALTERNATIVE, rho_s held at 2 MOhm/sq: D (m2/s) | rho_s | 1.003 | 0.842 | 0.777 | 0.657 |
| diffusion | ALTERNATIVE, rho_s held at 2 MOhm/sq: drain time (ms) | rho_s | 17.1 | 20.4 | 22.1 | 26.2 |
| diffusion | rho_s needed for the fitted recovery tau = 58 +- 17 ms, chamber A (MOhm/sq) | rho_s (with D from the fit) | 6.8 | 5.7 | 5.2 | 4.4 |
| diffusion | rho_s needed for the fitted recovery tau = 82 +- 48 ms, chamber C (MOhm/sq) | rho_s (with D from the fit) | 9.6 | 8.0 | 7.4 | 6.3 |
| c' | charge density per e-fold, sig0 = c' V_e (pC/cm2), V_e = 21.7 V | c' | 1082 | 1288 | 1397 | 1651 |
| c' | sag from the chamber-average parasitic density, 66 pC/cm2 (V) | c' | 1.33 | 1.12 | 1.03 | 0.87 |
| c' | sag at strip 32 from the waveform lobe, dedicated (V) | c' | 10.2 | 8.5 | 7.9 | 6.7 |
| c' | sag at strip 32 from the compression, parasitic (V) = V_e ln(1+x) | none | 3.88 | 3.88 | 3.88 | 3.88 |
| c' | density at strip 32 from the compression, parasitic (pC/cm2) | c' | 194 | 230 | 250 | 295 |
| c' | enhancement over the chamber average, from the compression | c' | 2.92 | 3.48 | 3.77 | 4.46 |
| c' | enhancement over the chamber average, from the waveform lobe | capture | 4.14 | 4.14 | 4.14 | 4.14 |
| c' | compression / lobe (the two densitometers) | c' | 0.71 | 0.84 | 0.91 | 1.08 |
| c' | per-proton deficit predicted from the lobe density (%)  [measured 7.6] | c' | 10.1 | 8.8 | 8.2 | 7.1 |
| c' | per-proton deficit predicted from the chamber average (%)  [measured 7.6] | c' | 2.9 | 2.4 | 2.3 | 1.9 |
| c' | stored energy of the sheet, parasitic average 66 pC/cm2, whole chamber (uJ) | c' | 0.064 | 0.053 | 0.049 | 0.042 |
| c' | deficit measured at strip 32 (%) | none | 7.6 | 7.6 | 7.6 | 7.6 |
| gamma-flash | sag at the end of a 90 pC/cm2 pulse (V) | c' | 1.81 | 1.52 | 1.40 | 1.18 |
| gamma-flash | gain lower for the last electrons, 1-exp(-dV/22 V) (%) | c' | 7.9 | 6.7 | 6.2 | 5.2 |
| gamma-flash | dedicated-minus-parasitic gain deficit at t = 0, predicted (%) | c' (D for the time) | 4.5 | 3.8 | 3.5 | 2.9 |
| gamma-flash | the same, both pulse types: gain lower after a dedicated pulse, average (%) | c' | 9.0 | 7.6 | 7.0 | 5.9 |
| gamma-flash | measured minus prediction at t = 0, chamber A (4.6 +- 0.9 %), in sigma | c' | +0.1 | +0.9 | +1.2 | +1.8 |
| gamma-flash | measured minus prediction at t = 0, chamber C (2.7 +- 1.2 %), in sigma | c' | -1.5 | -0.9 | -0.7 | -0.2 |
| gamma-flash | A and C combined (3.92 +- 0.72 %), in sigma | c' | -0.8 | +0.2 | +0.6 | +1.3 |
| gamma-flash | gain deficit at 1 ms after a dedicated pulse, chamber A (%) | none | 9.2 | 9.2 | 9.2 | 9.2 |
| gamma-flash | in-pulse sag coefficient k predicted, band 3.10 cm2 (1e-4 per pC) | c' | 6.92 | 5.81 | 5.36 | 4.53 |
| gamma-flash | same with the brief's band 5.65 cm2 (1e-4 per pC) | c' | 3.80 | 3.19 | 2.94 | 2.49 |
| gamma-flash | fitted k (0.55-1.46e-3) over the prediction, band 3.10 cm2 | c' | 0.8-2.1 | 0.9-2.5 | 1.0-2.7 | 1.2-3.2 |
| gamma-flash | fitted k + k_s (1.27e-3) over the prediction, band 3.10 cm2 | c' | 1.83 | 2.18 | 2.36 | 2.79 |
| gamma-flash | sheet c' that the fitted k would need, band 3.10 cm2 (uF/m2) | c' | 0.24-0.63 | 0.24-0.63 | 0.24-0.63 | 0.24-0.63 |
| capture | capture fraction used (named input) | capture | 0.850 | 0.850 | 0.850 | 0.850 |
| capture | capture if it scales with the pad share (inference, not a solver result) | capture | 0.850 | 0.868 | 0.876 | 0.889 |
| capture | gain of chamber A at 540 V (10^4), measured through the capture | capture | 2.50 | 2.45 | 2.43 | 2.39 |
| capture | primary electrons per dedicated pulse in A (10^7) | capture | 3.50 | 3.58 | 3.61 | 3.66 |
| capture | charge per readout channel in A (pC) | capture | 120 | 123 | 124 | 126 |
| capture | uniform strip share at 700/540 V (pC) | capture | 131 | 134 | 135 | 137 |
| capture | strip 32 over the uniform share | capture | 4.14 | 4.05 | 4.02 | 3.95 |
| none | charge of the chamber per pulse from the HV current (nC) | none | 143.4 | 143.4 | 143.4 | 143.4 |
| none | chamber-average parasitic density (pC/cm2) | none | 66.3 | 66.3 | 66.3 | 66.3 |
| none | gain e-fold (V) | none | 21.7 | 21.7 | 21.7 | 21.7 |
