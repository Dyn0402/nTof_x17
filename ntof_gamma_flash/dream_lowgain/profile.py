"""profile.py -- deliverable 4: the spatial profile of the flash charge across the strips.

For each FEU (chamber, view) and a chosen sub-run where the channels are not railed, the value per
channel is its mean integrated flash signal over the flash events of one beam class, minus the
same channel's mean over the pickup sub-runs (resistdrop270-300; removes the per-channel pickup).
Positions come from the reconstruction's own strip map (common/Mx17StripMap.Detector):
  x view: strip coordinate x_map runs along -u (u = local x); global = centre + u * U_HAT,
          U_HAT: A +x, B +z, C -x, D -z (ntof_tracking/reco/geometry.py, COORDINATES.md §2).
          The beam-axis projection sits at x_map = 199.29 - u_beam (~183 mm for every arm).
  y view: y_map increases upward (+y global, the beam direction, downstream), COORDINATES.md §2,
          fixed by external facts (cosmic-muon timing, PMT positions).
Passivated Y bands (common/mx17_active_area.TRUE_ACTIVE_BY_DET) and dead connectors are marked.

Parametrisation per view: a line-source form  f(s) = c0 * D^2 / (D^2 + (s - s0)^2)  (+ const),
and a quadratic; ratio of the strongest (95th percentile of a 9-strip running mean) to the mean
over live channels in the active area.

    ../../.venv/bin/python profile.py [--sub-A scan_drift800_resistdrop120] [--sub-D scan_drift800_resistdrop150]
Outputs: results/profile_<arm><view>.csv, results/profile_summary.json, out/.../profile_*.png
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

import dl_io as io  # noqa: E402
from scan_table import cache, channel_mask  # noqa: E402

sys.path.insert(0, os.path.join(io.REPO, 'common'))
from mx17_active_area import TRUE_ACTIVE_BY_DET  # noqa: E402

PICKUP_SUBS = [f'scan_drift800_resistdrop{d}' for d in (270, 280, 290, 300)]
ALIAS = {'A': 'mx17_3', 'B': 'mx17_2', 'C': 'mx17_6', 'D': 'mx17_7'}


def chan_mean(run, sub, feu, cls, ev):
    d = cache(run, sub, feu)
    e = ev[(ev.run == run) & (ev['sub'] == sub)].sort_values('i')
    sel = (e['cls'] == cls).to_numpy()
    return d['area'][sel].mean(0), d['area'][sel], (d['rmax_win'][sel] >= 4090).mean(0)


def lorentz(s, c0, s0, D, b):
    return c0 * D ** 2 / (D ** 2 + (s - s0) ** 2) + b


def running(x, k=9):
    out = np.full_like(x, np.nan)
    h = k // 2
    for i in range(len(x)):
        w = x[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w)]
        if len(w) >= k // 2:
            out[i] = w.mean()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sub-A', default='scan_drift800_resistdrop120')
    ap.add_argument('--sub-D', default='scan_drift800_resistdrop150')
    ap.add_argument('--cls', default='ded')
    a = ap.parse_args()
    cv = json.load(open(os.path.join(io.results_dir(), 'gain_fits.json')))['conv_area_per_fC']['600fC']
    ev = pd.read_csv(os.path.join(io.results_dir(), 'event_classes.csv'))
    mask = channel_mask()
    pos = io.strip_positions()
    beam_x = io.beam_axis_xmap()
    fmap = io.feu_table()
    subs = {'A': a.sub_A, 'D': a.sub_D}
    summ = {}
    fig, axs = plt.subplots(2, 2, figsize=(15, 9))
    for feu, (arm, view) in sorted(fmap.items(), key=lambda kv: (kv[1][0], kv[1][1])):
        if arm not in subs:
            continue
        sub = subs[arm]
        hv = io.hv_summary('run_6', sub)[arm]['resist_vmon']
        res = {}
        for cls in ('ded', 'par'):
            m, per_ev, rail = chan_mean('run_6', sub, feu, cls, ev)
            pk = np.mean([chan_mean('run_6', s, feu, cls, ev)[0] for s in PICKUP_SUBS], axis=0)
            res[cls] = (m - pk, rail, per_ev)
        net, rail, per_ev = res[a.cls]
        s = pos[feu]
        good = mask[feu] & (rail < 0.05)
        act = TRUE_ACTIVE_BY_DET[ALIAS[arm]][view]
        inact = (s >= act[0]) & (s <= act[1])
        use = good & inact
        q = net / cv
        mean_act = q[use].mean()
        rn = running(np.where(good, q, np.nan)[np.argsort(s)])
        s_sorted = np.sort(s)
        in_sorted = (s_sorted >= act[0] + 4) & (s_sorted <= act[1] - 4)
        strongest = np.nanpercentile(rn[in_sorted], 95)
        weakest = np.nanpercentile(rn[in_sorted], 5)
        # fits
        try:
            p0 = [q[use].max(), s[use][np.argmax(q[use])], 200.0, 0.0]
            pl, cl = curve_fit(lorentz, s[use], q[use], p0=p0, maxfev=20000,
                               bounds=([0, -400, 10, -np.inf], [np.inf, 800, 5000, np.inf]))
            el = np.sqrt(np.diag(cl))
        except Exception:
            pl, el = [np.nan] * 4, [np.nan] * 4
        pq = np.polyfit((s[use] - 199.29) / 199.29, q[use] / mean_act, 2)
        # centroid of the illumination over the active area
        cen = float(np.sum(s[use] * q[use]) / np.sum(q[use]))
        ratio_ded_par = float(res['ded'][0][use].mean() / res['par'][0][use].mean())
        # correlation of x-profile with the beam-axis projection
        summ[f'{arm}{view}'] = dict(
            sub=sub, V=hv, cls=a.cls, n_used=int(use.sum()), mean_fC=float(mean_act),
            strongest_over_mean=float(strongest / mean_act), weakest_over_mean=float(weakest / mean_act),
            centroid_mm=cen, beam_axis_xmap=float(beam_x[arm]) if view == 'x' else None,
            lorentz=dict(c0=float(pl[0]), s0=float(pl[1]), s0_err=float(el[1]), D=float(pl[2]), D_err=float(el[2]),
                         b=float(pl[3])),
            quad_norm_coeffs=[float(x) for x in pq], ded_over_par=ratio_ded_par,
            active_range=list(act))
        df = pd.DataFrame(dict(channel=np.arange(io.NC), pos_mm=s, good=mask[feu], active=inact,
                               net_fC_ded=res['ded'][0] / cv, net_fC_par=res['par'][0] / cv,
                               rail_frac=rail))
        df.to_csv(os.path.join(io.results_dir(), f'profile_{arm}{view}.csv'), index=False, float_format='%.4g')
        x = axs[0 if arm == 'A' else 1, 0 if view == 'x' else 1]
        x.plot(s[mask[feu]], q[mask[feu]], '.', ms=2.5, color='0.6', label='channel (good)')
        x.plot(s_sorted, rn, '-', color='k', lw=1, label='9-strip running mean')
        x.plot(s[~mask[feu]], np.zeros((~mask[feu]).sum()), 'rx', ms=3, label='masked (noisy/dead)')
        ss = np.linspace(0, 398.6, 200)
        if np.isfinite(pl[0]):
            x.plot(ss, lorentz(ss, *pl), 'C1--', lw=1, label=f'line-source fit s0={pl[1]:.0f} D={pl[2]:.0f} mm')
        x.axvspan(0, act[0], color='y', alpha=0.25, label='passivated' if view == 'y' else None)
        x.axvspan(act[1], 398.6, color='y', alpha=0.25)
        if view == 'x':
            x.axvline(beam_x[arm], color='b', ls=':', label='beam-axis projection')
            x.set_xlabel('x_map [mm]  (x_map runs along -u; u = local x)')
        else:
            x.set_xlabel('y_map [mm]  (+ = up = beam direction, downstream)')
        x.axhline(mean_act, color='g', lw=0.7, ls='-.', label=f'mean {mean_act:.1f} fC')
        x.set_title(f'{arm} {view}: net flash charge per channel, {sub[-13:]} ({hv:.0f} V), {a.cls} pulses')
        x.set_ylabel('fC per channel (600 fC range), gain included')
        x.grid(alpha=.3)
        x.legend(fontsize=6)
        x.set_ylim(min(0, np.nanpercentile(q, 1)) * 1.1, np.nanpercentile(q[mask[feu]], 99.5) * 1.2)
    plt.tight_layout()
    p = os.path.join(io.out_root(), f'profile_AD_{a.cls}.png')
    plt.savefig(p, dpi=90)
    print(p)
    json.dump(summ, open(os.path.join(io.results_dir(), 'profile_summary.json'), 'w'), indent=1)
    for k, v in summ.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    main()
