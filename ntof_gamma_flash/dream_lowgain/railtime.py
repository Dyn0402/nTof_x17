"""railtime.py -- a relative flash-density profile for all four chambers from the railed sub-runs.

At full gain (resistdrop0-40) every live channel rails. The time a channel spends at the upper rail
(samples >= 4090 within 0.24-3 us) and the time it first reaches the rail both depend
monotonically on the charge it receives: more charge reaches the CSA/shaper limit earlier and keeps
it there longer. They are NOT linear in charge, so this gives the shape of the profile (where
the illumination is high or low, and which edge is brighter), not ratios in fC. It is the only
handle on chambers B and C, whose channels are railed at every voltage of the scan (pickup at low
voltage, charge at high voltage).

    ../../.venv/bin/python railtime.py [--subs scan_drift800_resistdrop0 scan_drift800_resistdrop40]
Outputs: results/railtime_<sub>.csv, out/.../railtime_profile_<sub>.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dl_io as io  # noqa: E402
from scan_table import channel_mask  # noqa: E402

sys.path.insert(0, os.path.join(io.REPO, 'common'))
from mx17_active_area import TRUE_ACTIVE_BY_DET  # noqa: E402

ALIAS = {'A': 'mx17_3', 'B': 'mx17_2', 'C': 'mx17_6', 'D': 'mx17_7'}
S0, S1 = 12, 150


def running(x, s, k=9):
    o = np.argsort(s)
    xs = x[o]
    out = np.full_like(xs, np.nan, dtype=float)
    h = k // 2
    for i in range(len(xs)):
        w = xs[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w)]
        if len(w) >= h:
            out[i] = w.mean()
    return s[o], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subs', nargs='+', default=['scan_drift800_resistdrop0', 'scan_drift800_resistdrop40'])
    a = ap.parse_args()
    ev = pd.read_csv(os.path.join(io.results_dir(), 'event_classes.csv'))
    mask = channel_mask()
    pos = io.strip_positions()
    bx = io.beam_axis_xmap()
    fmap = io.feu_table()
    for sub in a.subs:
        e = ev[(ev.run == 'run_6') & (ev['sub'] == sub)].sort_values('i')
        ded = (e['cls'] == 'ded').to_numpy()
        rows = []
        fig, axs = plt.subplots(2, 4, figsize=(20, 8))
        for feu, (arm, view) in sorted(fmap.items(), key=lambda kv: kv[1]):
            cube = io.load_feu('run_6', sub, feu)[0][:, S0:S1, :]
            over = (cube >= 4090)
            n_over = over.sum(1).astype(float)                    # [ev, ch] samples at rail
            first = np.where(over.any(1), over.argmax(1), np.nan) + S0
            dur = n_over[ded].mean(0) * io.DT_NS
            t1 = np.nanmean(first[ded], 0) * io.DT_NS
            g = mask[feu]
            s = pos[feu]
            for ch in range(io.NC):
                rows.append(dict(arm=arm, view=view, channel=ch, pos_mm=s[ch], good=bool(g[ch]),
                                 rail_dur_ns=dur[ch], t_first_rail_ns=t1[ch]))
            col = 'ABCD'.index(arm)
            x = axs[0 if view == 'x' else 1, col]
            ss, rd = running(np.where(g, dur, np.nan), s)
            x.plot(s[g], dur[g], '.', ms=2, color='0.6')
            x.plot(ss, rd, 'k-', lw=1, label='time at upper rail (ded mean)')
            x2 = x.twinx()
            ss, rt = running(np.where(g, t1, np.nan), s)
            x2.plot(ss, rt, 'C1-', lw=1, label='first rail time')
            x2.set_ylabel('first rail time [ns]', color='C1')
            act = TRUE_ACTIVE_BY_DET[ALIAS[arm]][view]
            x.axvspan(0, act[0], color='y', alpha=0.25)
            x.axvspan(act[1], 398.6, color='y', alpha=0.25)
            if view == 'x':
                x.axvline(bx[arm], color='b', ls=':')
            x.set_title(f'{arm} {view} ({sub[-14:]})')
            x.set_xlabel('x_map [mm] (along -u)' if view == 'x' else 'y_map [mm] (+ = up, downstream)')
            x.set_ylabel('ns at rail')
            x.grid(alpha=.3)
        plt.tight_layout()
        p = os.path.join(io.out_root(), f'railtime_profile_{sub[-15:]}.png')
        plt.savefig(p, dpi=80)
        plt.close()
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(io.results_dir(), f'railtime_{sub[-15:]}.csv'), index=False, float_format='%.4g')
        print(p)
        for (arm, view), g in df[df.good].groupby(['arm', 'view']):
            act = TRUE_ACTIVE_BY_DET[ALIAS[arm]][view]
            gg = g[(g.pos_mm > act[0]) & (g.pos_mm < act[1])]
            lo = gg[gg.pos_mm < np.percentile(gg.pos_mm, 20)]
            hi = gg[gg.pos_mm > np.percentile(gg.pos_mm, 80)]
            mid = gg[(gg.pos_mm > np.percentile(gg.pos_mm, 40)) & (gg.pos_mm < np.percentile(gg.pos_mm, 60))]
            print(f'  {arm}{view}: rail dur low-edge20% {lo.rail_dur_ns.mean():.0f}  mid {mid.rail_dur_ns.mean():.0f}  '
                  f'high-edge20% {hi.rail_dur_ns.mean():.0f} ns | first-rail {lo.t_first_rail_ns.mean():.0f} / '
                  f'{mid.t_first_rail_ns.mean():.0f} / {hi.t_first_rail_ns.mean():.0f} ns')


if __name__ == '__main__':
    main()
