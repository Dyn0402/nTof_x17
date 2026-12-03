"""explore_lowv.py -- compare the low-voltage run_6 flash waveforms with the background_0V nulls.

For each FEU it averages the pedestal-subtracted waveform over good channels and over the flash
events of one beam class (dedicated or parasitic), for a list of run_6 sub-runs and for the run_5
and run_4 nulls, and overlays them. Also overlays the per-connector averages for the lowest
voltage and the null.

    ../../.venv/bin/python explore_lowv.py [--cls ded] [--feus 3 4 1 2]
Output: $WORK_DATA/.../out/dream_lowgain/lowv_vs_null_<cls>.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dl_io as io  # noqa: E402
from scan_table import cache, channel_mask  # noqa: E402

SUBS = ['scan_drift800_resistdrop200', 'scan_drift800_resistdrop240', 'scan_drift800_resistdrop270',
        'scan_drift800_resistdrop290', 'scan_drift800_resistdrop300', 'scan_drift800_resistdrop310']


def class_wf(run, sub, feu, cls, ev, mask):
    """Event-mean waveform per channel would need the full cube; instead use evwf (channel mean over
    ALL channels) -- recompute over good channels from chwf is not possible per class, so this
    uses evwf, which averages all 512 channels of the FEU."""
    d = cache(run, sub, feu)
    e = ev[(ev.run == run) & (ev['sub'] == sub)].sort_values('i')
    sel = (e['cls'] == cls).to_numpy()
    return d['evwf'][sel].mean(0), int(sel.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cls', default='ded')
    ap.add_argument('--feus', type=int, nargs='+', default=[3, 4, 1, 2, 5, 6, 7, 8])
    a = ap.parse_args()
    ev = pd.read_csv(os.path.join(io.results_dir(), 'event_classes.csv'))
    mask = channel_mask()
    fmap = io.feu_table()
    n = len(a.feus)
    fig, ax = plt.subplots(n, 1, figsize=(12, 2.6 * n), squeeze=False)
    t = np.arange(io.NS) * io.DT_NS / 1000
    for k, feu in enumerate(a.feus):
        x = ax[k, 0]
        cmap = plt.get_cmap('viridis')
        for j, sub in enumerate(SUBS):
            w, nn = class_wf('run_6', sub, feu, a.cls, ev, mask)
            hv = io.hv_summary('run_6', sub)[fmap[feu][0]]['resist_vmon']
            x.plot(t, w, color=cmap(j / len(SUBS)), lw=1, label=f'{hv:.0f} V (n={nn})')
        for run, ls in (('run_5', '--'), ('run_4', ':')):
            w, nn = class_wf(run, 'background_0V', feu, a.cls, ev, mask)
            x.plot(t, w, 'r', ls=ls, lw=1.2, label=f'{run} null (n={nn})')
        x.set_xlim(0, 8)
        x.set_title(f'FEU {feu} = chamber {fmap[feu][0]} {fmap[feu][1]}: mean over 512 ch, {a.cls} pulses')
        x.grid(alpha=.3)
        x.legend(fontsize=6, ncol=4)
        x.set_ylabel('ADC - ped')
    ax[-1, 0].set_xlabel('t [us]')
    plt.tight_layout()
    out = os.path.join(io.out_root(), f'lowv_vs_null_{a.cls}.png')
    plt.savefig(out, dpi=80)
    print(out)


if __name__ == '__main__':
    main()
