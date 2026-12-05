"""scan.py -- HV-scan table of the flash charge for one run (Feb/May 2026, flash in the DREAM window).

For every cached sub-run (reduce.py) and FEU: the resist and drift voltage (hv_monitor medians), the
number of dedicated (> 600e10 p), parasitic (200-600e10 p) and other events, the fraction of
channel-events that touch the upper rail in 0.4-6 us, and the mean area per live channel in the
windows w3 (0.4-3 us) and w6 (0.4-6 us), in fC, for each beam class. The pickup reference P is the
same quantity in the run's pickup sub-run (resist 0 V, drift 0 V, beam on); the net charge is S - P.

ADC -> charge: DREAM reg1 0x891F/0xD023 (180 ns peaking, 50 us CSA) and reg6 0xFFFF (600 fC range),
the same as July run_6. 1 fC = 104.5 ADC x sample of area (dream_lowgain/results/dream_response.json,
shaper model; the area has no ballistic deficit). The 200 fC reading would divide all charges by 3.

    ../../../.venv/bin/python scan.py feb run_139 [--pickup resist_0V_drift_0V]
Output: results/scan_<camp>_<run>.csv
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

import lh_io as io
import reduce as rd

ADC_AREA_PER_FC = 104.5
DED, PAR_LO = 600.0, 200.0


def classes(e10):
    e = np.nan_to_num(e10, nan=-1)
    return np.where(e > DED, 'ded', np.where(e > PAR_LO, 'par', 'none'))


def live_mask(camp, run, sub, feu, d=None):
    """Live, quiet channels: pedestal-run sigma <= 3x the FEU median and > 0.3x it (a disconnected
    strip has a low noise), and a pickup present in the pickup sub-run is not required."""
    sig = io.prg_sigma(camp, run, sub, feu)
    if sig is None:
        return np.ones(io.NC, bool)
    med = np.nanmedian(sig)
    return (sig <= 3 * med) & (sig > 0.6 * med)


def subs_of(camp, run):
    fs = glob.glob(os.path.join(io.cache_dir(), f'{camp}_{run}_*_feu*.npz'))
    out = set()
    for f in fs:
        m = re.match(rf'{camp}_{run}_(.*)_feu(\d+)\.npz', os.path.basename(f))
        out.add(m.group(1))
    return sorted(out)


def class_means(d, key, live):
    cl = classes(d['e10'])
    out = {}
    for c in ('ded', 'par'):
        m = cl == c
        out[c] = (d[key][m][:, live].mean(0) / ADC_AREA_PER_FC if m.sum() else np.full(live.sum(), np.nan), int(m.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('camp')
    ap.add_argument('run')
    ap.add_argument('--pickup', default='resist_0V_drift_0V')
    ap.add_argument('--feus', type=int, nargs='*', default=[4, 5])
    a = ap.parse_args()
    rows = []
    subs = subs_of(a.camp, a.run)
    for feu in a.feus:
        pk = rd.load(a.camp, a.run, a.pickup, feu) if a.pickup in subs else None
        for sub in subs:
            d = rd.load(a.camp, a.run, sub, feu)
            if d is None:
                continue
            live = live_mask(a.camp, a.run, sub, feu)
            hv = io.hv_summary(a.camp, a.run, sub)
            hv = list(hv.values())[0] if hv else {}
            cl = classes(d['e10'])
            r = dict(run=a.run, sub=sub, feu=feu, V=hv.get('resist_vmon', np.nan), Vd=hv.get('drift_vmon', np.nan),
                     I_uA=hv.get('resist_imon', np.nan), n_ded=int((cl == 'ded').sum()), n_par=int((cl == 'par').sum()),
                     n_other=int((cl == 'none').sum()), n_live=int(live.sum()),
                     rail_ded=float(d['rail_hi'][cl == 'ded'][:, live].mean()) if (cl == 'ded').any() else np.nan,
                     rail_par=float(d['rail_hi'][cl == 'par'][:, live].mean()) if (cl == 'par').any() else np.nan,
                     rail_lo_ded=float(d['rail_lo'][cl == 'ded'][:, live].mean()) if (cl == 'ded').any() else np.nan)
            for key in ('area_w3', 'area_w6'):
                cm = class_means(d, key, live)
                pm = class_means(pk, key, live) if pk is not None else None
                for c in ('ded', 'par'):
                    r[f'{key}_{c}_fC'] = float(np.nanmean(cm[c][0]))
                    if pm is not None:
                        r[f'{key}_{c}_net_fC'] = float(np.nanmean(cm[c][0] - pm[c][0]))
                        r[f'{key}_{c}_pickup_fC'] = float(np.nanmean(pm[c][0]))
            rows.append(r)
    df = pd.DataFrame(rows).sort_values(['feu', 'Vd', 'V'])
    p = os.path.join(io.results_dir(), f'scan_{a.camp}_{a.run}.csv')
    df.to_csv(p, index=False, float_format='%.4g')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    cols = ['feu', 'sub', 'V', 'Vd', 'n_ded', 'n_par', 'rail_ded', 'rail_par', 'area_w3_ded_fC', 'area_w3_ded_net_fC',
            'area_w6_ded_net_fC', 'area_w6_par_net_fC', 'area_w6_ded_pickup_fC']
    print(df[[c for c in cols if c in df]].to_string(index=False))
    print(p)


if __name__ == '__main__':
    main()
