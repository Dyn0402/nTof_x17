# ntof_sipm_aging — do the SiPM walls age in the n_TOF beam?

Study of 2026-12-10. Question (Dylan): the scintillator-wall SiPMs might be ageing in the beam, and one wall's
gain looked different from the others (maybe the wall tested in February/May?). Can we see ageing or any change of
the SiPMs over the July–August beam time?

Report: `$WORK_DATA/ntof_sipm_aging/report.html` (generated; figures with their CSVs in `figures/`).
Status page (every SiPM, start against end, reuse outlook): <https://dylan-neff.web.cern.ch/x17/sipm.html>, drawn by
the site's `js/x17-sipm.js` from `data/x17-sipm.json`, which `export_site.py` writes into the site repo.

## The answer in short

- **The dark noise of every SiPM grows linearly with the protons delivered**, at 0.05–0.08 mV² per 10¹⁸ protons
  per wall. The plastic and liquid PMTs on the same digitisers stay flat to < 1 %, so the growth is in the SiPMs.
  This is the expected signature of neutron damage.
- **The signal of 30 of the 32 SiPMs changes by only −3 to +3 % over 17 July – 10 August**, all together, with a
  ±1 % day/night swing (highest at 05:00) from the hall temperature.
- **Two SiPMs lose signal steadily, ~0.6 % per day: wall C ch2 (−14 %) and wall D ch7 (−15 %) in 24 days.** Both were
  already the weakest of their wall, their bar partners do not fall, and their dark noise does not grow. This is not
  radiation damage. A falling overvoltage or a worsening coupling of those two SiPMs fits; the data cannot tell which.
- **Wall A is the low-signal wall (0.68 of the others), but it did not lose signal during the campaign.** Its
  SiPMs started July with as much dark noise as walls C and D accumulated over the whole campaign (3–4×10¹⁸
  protons' worth), while C and D extrapolate to zero just before their first data. That is what a wall already
  irradiated (the May test wall) would show. It is an inference: no record we have says which wall was in May.

## Three probes

| probe | data | period | what it sees |
|---|---|---|---|
| trigger-free bar coincidences | `ntof_scint_recovery` `pulsehist_v3` (BAR_r, BAR_g), 1–10 ms after the flash | 17 Jul – 10 Aug, 179 runs | each end's response; no trigger bias |
| MM-tagged particles | pass-1 scint-stack tables (`$WORK_DATA/ntof_pass1/ana/scint_stack/tracks`) | 27 Jul – 10 Aug, per sub-run | ln(a·cos θ) per end, position along the bar taken out; day/night |
| baseline noise before the flash | `ntof_scint_recovery` summaries (`noise_mV`) | 9 Jul – 10 Aug | dark noise: σ²(SiPM) − σ²(plastic PMTs) |

```bash
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.mm_tagged     # ~2 min
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.ntof_side
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.trends
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.make_figures
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.make_report
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.start_end     # ~3 min: spectra, medians, wall efficiency
PYTHONPATH=. .venv/bin/python -m ntof_sipm_aging.export_site   # -> dylan-cern-site/data/x17-sipm.json
# then in dylan-cern-site: python3 scripts/build.py && ./scripts/deploy-eos.sh
```

Outputs go to `$WORK_DATA/ntof_sipm_aging/` (override `X17_SIPM_AGING_OUT`).

## Gotchas

- **Wall D group 4 (ch7/8) sits on its trigger threshold** (MIP sum ~44 mV, threshold 37 mV). Its MM-tagged
  median follows the threshold (it jumps on runs 135–143, where D's edge was ~5 mV higher), not the gain. Use the
  trigger-free bars for it.
- **No single-photoelectron peak on the walls**: the 16-sample smoothing of `pulses.py` washes it out. The
  small-pulse spectra broaden over the campaign (more dark pile-up) but are not a gain measurement.
- **Two wall-noise configurations at ~2.8 mV** (11–13 July, 16–21 July) and a change-over on 21–22 July: excluded
  from the noise fits. The plastic-PMT floor steps from 0.575 to 0.63 mV on 22 July, so the noise growth is fitted
  per epoch, and wall A's head start is a same-time difference to C/D.
- **B ch8 and D ch5 were noisy at the start and quietened in the first week**: not damage, not explained.
- No temperature record: the common −1 to −3 % fall of the signal is the size of one day/night swing.
