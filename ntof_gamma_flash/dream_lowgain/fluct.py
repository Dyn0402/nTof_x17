"""fluct.py -- deliverable 7: event-to-event fluctuation and correlations of the flash charge.

At fixed voltage (chamber A at resistdrop120-150, D at resistdrop150-170: not railed, charge well
above the pickup) it uses the per-event, per-channel integrated signal minus the channel's
pickup mean (per class, over resistdrop270-300):
  - per channel: RMS/mean over events, within each beam class and pooled
  - per view and per chamber: the summed charge per event, RMS/mean within a class, and the
    histogram of the pooled values (dedicated ~8.5e12 and parasitic ~4.1e12 protons)
  - the correlation between channels far apart (|dch| > 200) and between views and chambers,
    within a class (beam-intensity bimodality removed) and pooled
  - the correlation of the chamber sum with the logged pulse intensity within a class
  - the pickup-only fluctuation from the low-voltage sub-runs, for comparison

    ../../.venv/bin/python fluct.py
Outputs: results/fluct_summary.json, out/.../fluct_*.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import dl_io as io  # noqa: E402
from scan_table import cache, channel_mask  # noqa: E402

PICKUP_DROPS = (270, 280, 290, 300)
SEL = {'A': (120, 130, 140, 150), 'D': (150, 160, 170)}


def per_event(sub, feu, mask, ev, pick):
    d = cache('run_6', sub, feu)
    e = ev[(ev.run == 'run_6') & (ev['sub'] == sub)].sort_values('i')
    g = mask[feu]
    a = d['area'][:, g]
    cls = e['cls'].to_numpy()
    net = a.copy()
    for c in ('ded', 'par'):
        net[cls == c] -= pick[(feu, c)][g]
    return net, cls, e['e10'].to_numpy(), (d['rmax_win'][:, g] >= 4090)


def main():
    ev = pd.read_csv(os.path.join(io.results_dir(), 'event_classes.csv'))
    mask = channel_mask()
    cv = json.load(open(os.path.join(io.results_dir(), 'gain_fits.json')))['conv_area_per_fC']['600fC']
    fmap = io.feu_table()
    pick = {}
    pick_ev = {}
    for feu in fmap:
        for c in ('ded', 'par'):
            vals = []
            evs = []
            for dd in PICKUP_DROPS:
                sub = f'scan_drift800_resistdrop{dd}'
                d = cache('run_6', sub, feu)
                e = ev[(ev.run == 'run_6') & (ev['sub'] == sub)].sort_values('i')
                sel = (e['cls'] == c).to_numpy()
                vals.append(d['area'][sel].mean(0))
                evs.append(d['area'][sel][:, mask[feu]].mean(1))
            pick[(feu, c)] = np.mean(vals, 0)
            pick_ev[(feu, c)] = np.concatenate(evs)
    out = {}
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    for ia, arm in enumerate(('A', 'D')):
        feus = [f for f, (a_, v) in sorted(fmap.items()) if a_ == arm]
        for dd in SEL[arm]:
            sub = f'scan_drift800_resistdrop{dd}'
            V = io.hv_summary('run_6', sub)[arm]['resist_vmon']
            res = {}
            sums = {}
            for feu in feus:
                view = fmap[feu][1]
                net, cls, e10, rail = per_event(sub, feu, mask, ev, pick)
                r = {}
                for c in ('ded', 'par'):
                    s = cls == c
                    x = net[s]
                    ch_rel = x.std(0, ddof=1) / x.mean(0)
                    tot = x.sum(1)
                    # far-apart channel correlations (within class)
                    nch = x.shape[1]
                    rng = np.random.default_rng(1)
                    i = rng.integers(0, nch, 3000)
                    j = rng.integers(0, nch, 3000)
                    far = np.abs(i - j) > 200
                    cc = np.corrcoef(x.T)
                    near = np.abs(i - j) == 1
                    r[c] = dict(n_ev=int(s.sum()),
                                ch_rms_over_mean_median=float(np.median(ch_rel)),
                                view_sum_rms_over_mean=float(tot.std(ddof=1) / tot.mean()),
                                view_sum_mean_fC=float(tot.mean() / cv),
                                corr_far_median=float(np.nanmedian(cc[i[far], j[far]])),
                                corr_adjacent_median=float(np.nanmedian(cc[i[near], j[near]])) if near.any() else None,
                                corr_sum_vs_e10=float(np.corrcoef(tot, e10[s])[0, 1]),
                                e10_rms_over_mean=float(np.nanstd(e10[s]) / np.nanmean(e10[s])),
                                pickup_view_mean_rms_fC=float(pick_ev[(feu, c)].std(ddof=1) / cv),
                                railed_frac=float(rail[s].mean()))
                    sums[(view, c)] = tot
                # pooled
                tot = net.sum(1)
                fl = np.isin(cls, ['ded', 'par'])
                xx = net[fl]
                cc = np.corrcoef(xx.T)
                rng = np.random.default_rng(2)
                i = rng.integers(0, xx.shape[1], 3000)
                j = rng.integers(0, xx.shape[1], 3000)
                far = np.abs(i - j) > 200
                r['pooled'] = dict(view_sum_rms_over_mean=float(tot[fl].std(ddof=1) / tot[fl].mean()),
                                   corr_far_median=float(np.nanmedian(cc[i[far], j[far]])),
                                   ded_over_par_sum=float(tot[cls == 'ded'].mean() / tot[cls == 'par'].mean()),
                                   e10_ded_over_par=float(np.nanmean(e10[cls == 'ded']) / np.nanmean(e10[cls == 'par'])))
                res[view] = r
                if dd == SEL[arm][0]:
                    x = axs[ia, 0 if view == 'x' else 1]
                    for c, col in (('ded', 'C3'), ('par', 'C0')):
                        x.hist(tot[cls == c] / cv / 1000, bins=25, color=col, alpha=0.6,
                               label=f'{c}: mean {tot[cls == c].mean() / cv / 1000:.2f} pC, '
                                     f'RMS/mean {tot[cls == c].std() / tot[cls == c].mean():.3f}')
                    x.set_xlabel(f'{arm} {view}: summed net charge over {mask[feu].sum()} channels per event [pC]')
                    x.set_title(f'{arm} {view}, {V:.0f} V (gain included), 600 fC conversion')
                    x.legend(fontsize=7)
                    x.grid(alpha=.3)
            # x-y correlation within class
            for c in ('ded', 'par'):
                if ('x', c) in sums and ('y', c) in sums:
                    res.setdefault('xy', {})[c] = float(np.corrcoef(sums[('x', c)], sums[('y', c)])[0, 1])
            if dd == SEL[arm][0]:
                x = axs[ia, 2]
                for c, col in (('ded', 'C3'), ('par', 'C0')):
                    x.plot(sums[('x', c)] / cv / 1000, sums[('y', c)] / cv / 1000, 'o', ms=3, color=col, label=c)
                x.set_xlabel(f'{arm} x sum [pC]')
                x.set_ylabel(f'{arm} y sum [pC]')
                x.set_title(f'{arm}: x vs y per event, r_ded={res["xy"]["ded"]:.2f} r_par={res["xy"]["par"]:.2f}')
                x.grid(alpha=.3)
                x.legend()
            out[f'{arm}_{sub}'] = dict(V=V, **res)
    plt.tight_layout()
    p = os.path.join(io.out_root(), 'fluct_A_D.png')
    plt.savefig(p, dpi=85)
    print(p)
    # chamber-chamber correlation: A and D at the same sub-run (both un-railed at 150)
    cc = {}
    for dd in (150, 160):
        sub = f'scan_drift800_resistdrop{dd}'
        tots = {}
        for feu, (arm, view) in fmap.items():
            if arm not in 'AD':
                continue
            net, cls, e10, rail = per_event(sub, feu, mask, ev, pick)
            tots[arm + view] = (net.sum(1), cls)
        r = {}
        for c in ('ded', 'par'):
            s = tots['Ax'][1] == c
            a = tots['Ax'][0][s] + tots['Ay'][0][s]
            d = tots['Dx'][0][s] + tots['Dy'][0][s]
            r[c] = float(np.corrcoef(a, d)[0, 1])
        cc[sub] = r
    out['corr_A_vs_D_chamber_sum'] = cc
    json.dump(out, open(os.path.join(io.results_dir(), 'fluct_summary.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1)[:6000])


if __name__ == '__main__':
    main()
