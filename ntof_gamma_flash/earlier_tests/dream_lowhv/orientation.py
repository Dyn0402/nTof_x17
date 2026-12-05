"""orientation.py -- which strip view of the February chamber (mx17_1) is vertical, and which end is up.

Two external facts are used, never a self-consistency test:
 1. Cosmic muons go down. With the chamber plane vertical (the February mounting, normal horizontal
    toward the beam), a downward muon crosses the drift gap while moving mostly along the vertical
    in-plane axis, so its hits spread over many strips of the view that measures the vertical
    coordinate and over few strips of the other view. run_37 (9 Feb, 09:10-10:00, self trigger,
    "No beam until noon", Ar/CF4/iC4H10 88/10/2, 30 mm) is used. Its events are cosmics and sparks.
 2. The Cs-137 + Y-88 sources were hung at the top of the chamber in run_38 ("from top"; the masking
    note calls it "top left") and put directly below the chamber in run_39 ("from bottom"). The hit
    centroid along the vertical view must move toward the end that is down in run_39.

For each self-triggered event and each FEU, hits with amplitude > AMP_MIN (hits_root) give the
span of the strip coordinate (max - min) and the number of strips. Events with more than NMAX
strips in a view (sparks, which light up whole connectors) are dropped, and the two fixed spark
spots of run_37 are masked in the source runs.

Result (2026-12-04): the cosmic test is inconclusive (run_37 has few events that are not sparks). The
source test decides: with the sources at the top, 27 % of the FEU 4 centroids are above 270 mm and 8 %
below 130 mm; with the sources below, 8 % are above 270 mm and 28 % below 130 mm. FEU 5 hardly changes.
So FEU 4 measures the vertical coordinate and larger s4 is up.

    ../../../.venv/bin/python orientation.py
Outputs: results/orientation.json, out/orientation_cosmics_sources.png
"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import uproot  # noqa: E402

import lh_io as io  # noqa: E402

AMP_MIN = 150
NMAX = 60
NMIN = 3


def hits(run, sub, feu):
    fs = sorted(glob.glob(os.path.join(io.subrun_dir('feb', run, sub), 'hits_root', f'*_{feu:02d}_hits.root')))
    dfs = []
    for k, f in enumerate(fs):
        u = uproot.open(f)
        if 'hits' not in [k.split(';')[0] for k in u.keys()]:
            continue
        t = u['hits']
        a = t.arrays(['eventId', 'channel', 'amplitude', 'sample'], library='pd')
        a['eventId'] = a['eventId'].astype(np.int64) + k * 10_000_000
        dfs.append(a)
    return pd.concat(dfs) if dfs else None


def per_event(run, subs):
    pos = io.strip_positions('feb', run)
    rows = []
    for sub in subs:
        per = {}
        for feu in (4, 5):
            h = hits(run, sub, feu)
            if h is None:
                continue
            h = h[h['amplitude'] > AMP_MIN].copy()
            h['s'] = pos[feu][2][h['channel'].to_numpy()]
            g = h.groupby('eventId')
            per[feu] = pd.DataFrame(dict(n=g.size(), span=g['s'].max() - g['s'].min(), cen=g['s'].mean(),
                                         smin=g['s'].min(), smax=g['s'].max(),
                                         tspan=g['sample'].max() - g['sample'].min()))
        if 4 not in per or 5 not in per:
            continue
        j = per[4].join(per[5], lsuffix='_4', rsuffix='_5', how='inner')
        j['sub'] = sub
        rows.append(j)
    return pd.concat(rows)


def main():
    res = {}
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    # 1. cosmics
    subs37 = sorted(os.path.basename(os.path.dirname(os.path.dirname(p))) for p in
                    glob.glob(os.path.join(io.data_root(), 'feb', 'run_37', '*', 'hits_root', '*_04_hits.root')))
    subs37 = sorted(set(subs37))
    ev = per_event('run_37', subs37)
    clean = ev[(ev.n_4 >= NMIN) & (ev.n_5 >= NMIN) & (ev.n_4 <= NMAX) & (ev.n_5 <= NMAX)]
    r = dict(n_events=int(len(ev)), n_clean=int(len(clean)),
             median_span_feu4_mm=float(clean.span_4.median()), median_span_feu5_mm=float(clean.span_5.median()),
             median_nstrips_feu4=float(clean.n_4.median()), median_nstrips_feu5=float(clean.n_5.median()),
             frac_span4_gt_span5=float((clean.span_4 > clean.span_5).mean()),
             median_tspan_samples_feu4=float(clean.tspan_4.median()),
             median_tspan_samples_feu5=float(clean.tspan_5.median()))
    res['cosmics_run_37'] = r
    print('cosmics', r)
    bins = np.linspace(0, 200, 41)
    axs[0, 0].hist(clean.span_4, bins, histtype='step', label='FEU 4 view', lw=1.5)
    axs[0, 0].hist(clean.span_5, bins, histtype='step', label='FEU 5 view', lw=1.5)
    axs[0, 0].set_xlabel('span of hit strips in one event [mm]')
    axs[0, 0].set_title(f'run_37 self-trigger, beam off (cosmics), {len(clean)} events with {NMIN}-{NMAX} strips/view')
    axs[0, 0].legend()
    axs[0, 1].hist2d(clean.span_5, clean.span_4, bins=[np.linspace(0, 150, 31)] * 2, cmap='Greys')
    axs[0, 1].plot([0, 150], [0, 150], 'r:')
    axs[0, 1].set_xlabel('span FEU 5 [mm]')
    axs[0, 1].set_ylabel('span FEU 4 [mm]')
    axs[0, 2].hist2d(clean.cen_5, clean.cen_4, bins=[np.linspace(0, 400, 41)] * 2, cmap='Greys')
    axs[0, 2].set_xlabel('centroid FEU 5 [mm]')
    axs[0, 2].set_ylabel('centroid FEU 4 [mm]')
    axs[0, 2].set_title('run_37 hit map (cosmic + spark candidates)')
    # 2. sources
    for k, (run, lab) in enumerate([('run_38', 'sources hung at the TOP'), ('run_39', 'sources directly BELOW')]):
        subs = sorted(set(os.path.basename(os.path.dirname(os.path.dirname(p))) for p in
                          glob.glob(os.path.join(io.data_root(), 'feb', run, '*', 'hits_root', '*_04_hits.root'))))
        e = per_event(run, subs)
        c = e[(e.n_4 >= 1) & (e.n_5 >= 1) & (e.n_4 <= NMAX) & (e.n_5 <= NMAX)]
        # the two fixed spark/noise spots seen in run_37 without sources (FEU 4 ~385 mm with FEU 5
        # 225-270 mm, and a line at FEU 4 190-210 mm) are masked: they do not move with the sources
        spot = ((c.cen_4 > 365) & (c.cen_5 > 225) & (c.cen_5 < 270)) | ((c.cen_4 > 190) & (c.cen_4 < 210))
        c = c[~spot]
        res[f'sources_{run}'] = dict(label=lab, n_events=int(len(e)), n_used=int(len(c)),
                                     frac_feu4_below_130=float((c.cen_4 < 130).mean()),
                                     frac_feu4_above_270=float((c.cen_4 > 270).mean()),
                                     mean_cen_feu4=float(c.cen_4.mean()), median_cen_feu4=float(c.cen_4.median()),
                                     mean_cen_feu5=float(c.cen_5.mean()), median_cen_feu5=float(c.cen_5.median()),
                                     frac_feu4_below_100=float((c.cen_4 < 100).mean()),
                                     frac_feu4_above_300=float((c.cen_4 > 300).mean()),
                                     frac_feu5_below_100=float((c.cen_5 < 100).mean()),
                                     frac_feu5_above_300=float((c.cen_5 > 300).mean()))
        print(run, res[f'sources_{run}'])
        axs[1, k].hist2d(c.cen_5, c.cen_4, bins=[np.linspace(0, 400, 41)] * 2, cmap='Greys')
        axs[1, k].set_xlabel('centroid FEU 5 [mm]')
        axs[1, k].set_ylabel('centroid FEU 4 [mm]')
        axs[1, k].set_title(f'{run}: {lab} ({len(c)} events)')
        axs[1, 2].hist(c.cen_4, np.linspace(0, 400, 41), histtype='step', density=True, lw=1.5,
                       label=f'{run} FEU 4 ({lab})')
        axs[1, 2].hist(c.cen_5, np.linspace(0, 400, 41), histtype='step', density=True, lw=1, ls='--',
                       label=f'{run} FEU 5')
    axs[1, 2].legend(fontsize=7)
    axs[1, 2].set_xlabel('event centroid [mm]')
    plt.tight_layout()
    p = os.path.join(io.out_root(), 'orientation_cosmics_sources.png')
    plt.savefig(p, dpi=80)
    print(p)
    json.dump(res, open(os.path.join(io.results_dir(), 'orientation.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
