#!/usr/bin/env python3
"""
spe_summary.py -- turn the spe_tail.py outputs into the photoelectron calibration of the
four liquid cells: the mean SPE area and amplitude, and the area of a scintillation pulse
as a function of its amplitude.  Together they convert any liquid amplitude (mV, as the
PSA and the C4 study report it) into a number of photoelectrons.

    python -m ntof_liquid_study.data.spe_summary          # -> $WORK_DATA/ntof_liquid_study/spe/spe_calib.json

The SPE spectrum is cut at the search threshold (1.3 or 1.8 mV on a 3-sample mean).
The low-charge part of a PMT's SPE spectrum is lost below it, so the mean SPE area is
biased high and the photoelectron counts derived from it are biased low.  The two
thresholds bracket this: the 1.3 mV value is the one we quote, and the 1.8 mV value
shows the size of the bias (+15-20 %).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

BASE = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study' / 'spe'
RUNS = ['224460_0050', '224620_0043', '224700_0056', '224712_0019']
AMP_BINS = [16, 20, 25, 30, 40, 60, 100, 200, 400]
#: the C4 cosmic-muon MPV amplitudes, mV (ntof_calorimetry c4/mip_scale.csv)
MUON_MPV_MV = {'A': 27.78, 'C': 22.77, 'D': 20.26}
ZS_MV = {'A': 16.0, 'B': 16.0, 'C': 18.0, 'D': 17.0}


def load(det: str, key: str, thr: str) -> np.ndarray:
    return np.concatenate([np.load(BASE / f'flash_{r}{thr}' / 'spe_tail.npz')[f'LIQ{det}_{key}']
                           for r in RUNS])


def main():
    out = {}
    for d in 'ABCD':
        r = {}
        for thr, tag in (('_t13', 'thr1p3'), ('', 'thr1p8')):
            t = load(d, 'tail', thr)
            t = t[t[:, 3] < 400]            # no baseline undershoot after a huge pulse
            p = load(d, 'pre', thr)
            per_run = [float(np.load(BASE / f'flash_{x}{thr}' / 'spe_tail.npz')[f'LIQ{d}_tail'][:, 2].mean())
                       for x in RUNS]
            r[tag] = dict(n_tail=int(len(t)), n_dark=int(len(p)),
                          spe_area_mean=float(t[:, 2].mean()), spe_area_median=float(np.median(t[:, 2])),
                          spe_amp_mean=float(t[:, 0].mean()), dark_area_mean=float(p[:, 2].mean()),
                          spe_area_by_run=per_run)
        m = load(d, 'main_area', '')
        curve = []
        for lo, hi in zip(AMP_BINS[:-1], AMP_BINS[1:]):
            s = (m[:, 0] > lo) & (m[:, 0] < hi)
            if s.sum() > 20:
                curve.append(dict(amp_lo=lo, amp_hi=hi, n=int(s.sum()),
                                  amp_med=float(np.median(m[s, 0])),
                                  area_med=float(np.median(m[s, 1]))))
        r['area_vs_amp'] = curve
        q1 = r['thr1p3']['spe_area_mean']
        amps = np.array([c['amp_med'] for c in curve])
        areas = np.array([c['area_med'] for c in curve])

        def npe(a_mv):
            # area/amplitude ratio interpolated in amplitude, held flat outside the data
            return float(a_mv * np.interp(a_mv, amps, areas / amps) / q1) if len(amps) else None

        r['pe_per_mv_at_20'] = npe(20.0) / 20.0 if len(amps) else None
        r['zs_mv'] = ZS_MV[d]
        r['zs_pe'] = npe(ZS_MV[d])
        if d in MUON_MPV_MV:
            r['muon_mpv_mv'] = MUON_MPV_MV[d]
            r['muon_mpv_pe'] = npe(MUON_MPV_MV[d])
            r['muon_mpv_pe_thr1p8'] = npe(MUON_MPV_MV[d]) * q1 / r['thr1p8']['spe_area_mean']
        r['pmt_gain'] = q1 * 1e-12 / 50.0 / 1.602e-19   # mV*ns / 50 Ohm -> electrons
        out[d] = r
        print(d, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                             if k not in ('area_vs_amp', 'thr1p3', 'thr1p8')}),
              'SPE area', round(q1, 1), 'mV ns')
    (BASE / 'spe_calib.json').write_text(json.dumps(out, indent=1))
    print('wrote', BASE / 'spe_calib.json')


if __name__ == '__main__':
    main()
