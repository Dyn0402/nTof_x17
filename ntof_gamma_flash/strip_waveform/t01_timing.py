#!/usr/bin/env python3
"""Part 1: absolute timing of the strip pulse against the gamma flash, run 224709.

Reference: the beam pickup PKUP, timed the same way in both products (argmax of the
flash block after subtracting the median of its first 2 us).

  * strip (MMA, mm_224709.npz): per bunch and bunch-averaged, the onset of the pulse,
    measured as the first crossing of fixed fractions (2, 5, 10, 20, 50 %) of the
    pulse's early maximum, and by extrapolating the leading edge to zero.
  * scintillators (flash_tail/224709, 16 bunches with the same event counters):
    LIQA-D and PSSA-D (never gated; negative-going), and the gated walls' clamped
    flash leak (WALA-D, positive), timed by the same fractions of their own peak.

Writes results/timing_224709.json and figures timing_*.png.

usage: t01_timing.py [--data DIR]
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import uproot

from common import Aug, data_dir, fig_dir, RESULTS, MV_PER_COUNT_AUG, T_GAMMA_NS

DETS = {0: 'WALA', 1: 'WALB', 2: 'WALC', 3: 'WALD', 4: 'PSSA', 5: 'PSSB', 6: 'PSSC',
        7: 'PSSD', 8: 'LIQA', 9: 'LIQB', 10: 'LIQC', 11: 'LIQD', 12: 'PKUP'}
FRACS = (0.02, 0.05, 0.1, 0.2, 0.5)


def pkup_time(s):
    a = s.astype(np.int32)
    dv = a - np.median(a[:2000])
    return int(np.argmax(dv)), float(dv.max())


def edge_times(x, lo, hi, fracs=FRACS, early_ns=300):
    """Leading-edge times of a positive-going pulse in [lo, hi).

    A coarse edge is the first crossing of 30 % of the maximum in the window; the
    'early maximum' is the maximum over [coarse - 50, coarse + early_ns]; each
    fraction's time is the LAST upward crossing of that level before the coarse edge
    (searching backwards, so noise excursions earlier in the window do not fire it),
    with linear interpolation. Returns ({frac: time}, early max)."""
    seg = x[lo:hi]
    c = int(np.argmax(seg > 0.3 * seg.max()))
    pk = seg[max(c - 50, 0):c + early_ns].max()
    out = {}
    for f in fracs:
        thr = f * pk
        below = np.flatnonzero(seg[:c + 1] <= thr)
        if below.size == 0 or below[-1] + 1 >= seg.size:
            out[f] = np.nan
            continue
        k = below[-1] + 1
        y0, y1 = seg[k - 1], seg[k]
        out[f] = lo + k - 1 + (thr - y0) / (y1 - y0)
    return out, pk


def scint(D):
    """Per (bunch, det, detn): edge times relative to the same bunch's PKUP peak."""
    rows = []
    for fn in sorted((D / 'flash_tail/224709').glob('flash_224709_*.root')):
        f = uproot.open(fn)
        a = f['blocks'].arrays(['bunch', 'det', 'detn', 'tof0', 'samples'],
                               cut='tof0 == 0', library='np')
        pk = {}
        for b, det, s in zip(a['bunch'], a['det'], a['samples']):
            if det == 12:
                pk[b] = pkup_time(s)
        for b, det, dn, s in zip(a['bunch'], a['det'], a['detn'], a['samples']):
            if det == 12 or b not in pk:
                continue
            x = s.astype(np.float64)
            base = np.median(x[9000:11000])
            sig = x - base if det <= 3 else base - x       # walls positive, others negative
            noise = np.std(x[9000:11000])
            e, amp = edge_times(sig, 11300, 11900, early_ns=100)
            rows.append(dict(bunch=int(b), det=DETS[int(det)], detn=int(dn),
                             amp=float(amp), noise=float(noise),
                             **{f't{int(fr * 100)}': float(e[fr] - pk[b][0]) for fr in FRACS},
                             t_abs10=float(e[0.1]), pk_t=pk[b][0], pk_amp=pk[b][1]))
    return rows


HS_T = np.arange(-2500, 0)         # ns relative to PKUP, window for the high-statistics mean
HS_BASE = (-2500, -1850)
HS_NSIG = 3.0


def hs_edges(mt):
    """Onset and bulk half-rise of one high-statistics mean trace (counts, on HS_T).

    Linear baseline over HS_BASE, 5-ns boxcar. Onset = first sample of the last run above
    HS_NSIG x the baseline rms of the smoothed trace before the 30 % crossing (the first
    departure from zero). Early plateau = maximum of a 50-ns boxcar in [onset, onset + 500].
    Half-rise = last upward crossing of 50 % of that plateau before the 30 % crossing...
    taken here as the first crossing of 50 % after the onset (linear interpolation)."""
    t = HS_T
    pre = (t >= HS_BASE[0]) & (t < HS_BASE[1])
    y = mt - np.polyval(np.polyfit(t[pre], mt[pre], 1), t)
    s5 = np.convolve(y, np.ones(5) / 5, 'same')
    s50 = np.convolve(y, np.ones(50) / 50, 'same')
    noise = s5[pre].std()
    post = t >= -1850
    c30 = np.flatnonzero(post & (s5 > 0.3 * s5[post].max()))[0]
    below = np.flatnonzero(s5[:c30] <= HS_NSIG * noise)
    k0 = below[-1] + 1
    onset = float(t[k0])
    win = (t >= onset) & (t < onset + 500)
    plat = s50[win].max()
    k = k0 + int(np.argmax(s5[k0:] >= 0.5 * plat))
    y0, y1 = s5[k - 1], s5[k]
    t50 = float(t[k - 1] + (0.5 * plat - y0) / (y1 - y0))
    return onset, t50, float(noise), float(plat)


def high_stat_onset(A, nboot=100, seed=3):
    """First departure and bulk half-rise of the strip's mean pulse, all good bunches of a
    drift voltage aligned on their own PKUP peak, plus all drifts together. Uncertainty:
    bootstrap over bunches (16-84 % half-width). The delay t50 - onset uses no other channel,
    so it does not depend on any cable."""
    rng = np.random.default_rng(seed)
    good = (A.plat >= 0) & A.valid
    X = np.zeros((A.dev.shape[0], HS_T.size), np.float32)
    for b in np.flatnonzero(good):
        o = int(A.pk_t[b])
        X[b] = A.dev[b, o + HS_T[0]:o + HS_T[-1] + 1]
    drift = np.array([A.P[i]['drift'] if i >= 0 else -1 for i in A.plat])
    out = {}
    for name, sel in (('700', good & (drift == 700)), ('600', good & (drift == 600)),
                      ('500', good & (drift == 500)), ('all', good)):
        rows = np.flatnonzero(sel)
        on, t50, nz, pl = hs_edges(X[rows].mean(0))
        bo = []
        for _ in range(nboot):
            r = rng.choice(rows, rows.size, replace=True)
            o_, h_, _, _ = hs_edges(X[r].mean(0))
            bo.append((o_, h_, h_ - o_))
        bo = np.array(bo)
        e = lambda j: float(0.5 * (np.percentile(bo[:, j], 84) - np.percentile(bo[:, j], 16)))
        out[name] = dict(n_bunch=int(rows.size), onset_ns=on, onset_err=e(0), half_rise_ns=t50,
                         half_rise_err=e(1), delay_ns=t50 - on, delay_err=e(2),
                         noise_counts=nz, early_plateau_counts=pl)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    args = ap.parse_args()
    D = data_dir(args.data)
    FIG = fig_dir(D)
    A = Aug(D)
    res = {}

    # ---------------- scintillators -------------------------------------------
    rows = scint(D)
    by = {}
    for r in rows:
        by.setdefault(r['det'], []).append(r)
    sc = {}
    for det, rr in sorted(by.items()):
        good = [r for r in rr if r['amp'] > 20 * r['noise']]
        if not good:
            continue
        sc[det] = dict(n=len(good), n_all=len(rr),
                       **{k: float(np.nanmedian([r[k] for r in good]))
                          for k in ('t2', 't5', 't10', 't20', 't50')},
                       t10_spread=float(np.nanstd([r['t10'] for r in good])),
                       t_abs10=float(np.nanmedian([r['t_abs10'] for r in good])),
                       amp=float(np.median([r['amp'] for r in good])))
    res['scintillators_vs_pkup_ns'] = sc
    pkt = {r['bunch']: r['pk_t'] for r in rows}
    # same PKUP timing in both products?
    bidx = {int(b): i for i, b in enumerate(A.raw['bunch'])}
    d_pk = [pkt[b] - A.raw['pkup'][A.raw['pkup'][:, 0] == bidx[b], 2][0] for b in pkt]
    res['pkup_consistency_ns'] = dict(n=len(d_pk), max_abs=float(np.max(np.abs(d_pk))))

    # ---------------- strip ----------------------------------------------------
    dev = A.dev
    pk_t = A.pk_t
    good = (A.plat >= 0) & A.valid
    # per-bunch edge times on a 5-ns smoothed trace, relative to PKUP
    k5 = np.ones(5) / 5
    per = []
    for b in np.flatnonzero(good):
        x = np.convolve(dev[b, 11000:13000], k5, 'same')
        xx = np.zeros(30000)
        xx[11000:13000] = x
        e, amp = edge_times(xx, 11400, 12900)
        per.append([e[f] - pk_t[b] for f in FRACS] + [amp, b])
    per = np.array(per)
    # bunch-averaged pulse aligned on each bunch's PKUP time
    ref = int(np.median(pk_t[good]))
    t = np.arange(-2500, 2500)
    res_planes = []
    al = {}
    for i, p in enumerate(A.P):
        for cls in ('ded', 'par'):
            m = A.sel(i, cls) & A.valid
            if m.sum() < 5:
                continue
            acc = np.zeros(t.size)
            for b in np.flatnonzero(m):
                o = int(pk_t[b])
                acc += dev[b, o + t[0]:o + t[-1] + 1]
            mt = acc / m.sum()
            al[(i, cls)] = mt
            xx = np.zeros(30000)
            xx[:t.size] = mt
            e, amp = edge_times(xx, 500, 2500)
            # leading-edge extrapolation: line through the 20 % and 50 % crossings
            ext = e[0.2] - 0.2 * (e[0.5] - e[0.2]) / 0.3
            noise = mt[:1500].std()
            sm = np.convolve(mt, k5, 'same')
            c30 = int(np.argmax(sm > 0.3 * sm[500:2500].max()))
            first5s = int(np.flatnonzero(sm[:c30] <= 5 * noise / np.sqrt(5))[-1]) + 1
            res_planes.append(dict(plateau=i, drift=p['drift'], resist=p['resist'], cls=cls,
                                   n=int(m.sum()),
                                   **{f't{int(f * 100)}': float(e[f] + t[0]) for f in FRACS},
                                   t_extrap=float(ext + t[0]), t_5sigma=float(first5s + t[0]),
                                   early_max_mV=float(amp * MV_PER_COUNT_AUG)))
    res['strip_vs_pkup_ns'] = res_planes
    tab = np.array([[r['t2'], r['t5'], r['t10'], r['t20'], r['t50'], r['t_extrap'], r['t_5sigma']]
                    for r in res_planes])
    res['strip_summary_ns'] = {k: dict(median=float(np.nanmedian(tab[:, j])),
                                       p10=float(np.nanpercentile(tab[:, j], 10)),
                                       p90=float(np.nanpercentile(tab[:, j], 90)))
                               for j, k in enumerate(('t2', 't5', 't10', 't20', 't50',
                                                      't_extrap', 't_5sigma'))}
    res['strip_per_bunch_t10'] = dict(median=float(np.nanmedian(per[:, 2])),
                                      rms_core=float(np.nanstd(per[:, 2][np.abs(per[:, 2] - np.nanmedian(per[:, 2])) < 50])))
    # dedicated vs parasitic walk on the strip
    walk = []
    for i in range(len(A.P)):
        r = {x['cls']: x for x in res_planes if x['plateau'] == i}
        if 'ded' in r and 'par' in r:
            walk.append(r['ded']['t10'] - r['par']['t10'])
    res['strip_t10_walk_ded_minus_par_ns'] = dict(median=float(np.median(walk)),
                                                   values=[float(w) for w in walk])

    # high-statistics mean pulse: the onset quoted in the findings
    res['strip_high_stat'] = high_stat_onset(A)

    # ---------------- comparison ----------------------------------------------
    liq =np.median([sc[d]['t10'] for d in sc if d.startswith('LIQ')])
    pss = np.median([sc[d]['t10'] for d in sc if d.startswith('PSS')])
    wal = np.median([sc[d]['t10'] for d in sc if d.startswith('WAL')])
    s10 = res['strip_summary_ns']['t10']['median']
    s2 = res['strip_summary_ns']['t2']['median']
    res['comparison'] = dict(
        liq_t10=float(liq), pss_t10=float(pss), wall_leak_t10=float(wal),
        strip_t2=float(s2), strip_t10=float(s10),
        strip_minus_liq_t10=float(s10 - liq), strip_t2_minus_liq_t10=float(s2 - liq),
        strip_onset_high_stat=res['strip_high_stat']['all']['onset_ns'],
        strip_onset_minus_liq_t2=float(res['strip_high_stat']['all']['onset_ns']
                                       - np.median([sc[d]['t2'] for d in sc if d.startswith('LIQ')])),
        strip_onset_minus_wall_t2=float(res['strip_high_stat']['all']['onset_ns']
                                        - np.median([sc[d]['t2'] for d in sc if d.startswith('WAL')])),
        t_gamma_ns=T_GAMMA_NS)

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / 'timing_224709.json', 'w') as f:
        json.dump(res, f, indent=1)

    # ---------------- figure -----------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    tt = t
    for (i, cls), mt in al.items():
        p = A.P[i]
        if cls != 'ded' or p['drift'] != 700 or p['resist'] not in (500, 520, 540, 560, 570):
            continue
        ax[0].plot(tt, mt / mt[2500:2900].max(), lw=1, label=f"strip, 700/{p['resist']} V")
    # scintillator averages
    for fn in sorted((D / 'flash_tail/224709').glob('flash_224709_*.root'))[:1]:
        f = uproot.open(fn)
        a = f['blocks'].arrays(['bunch', 'det', 'tof0', 'samples'], cut='tof0 == 0', library='np')
        pk = {b: pkup_time(s)[0] for b, d, s in zip(a['bunch'], a['det'], a['samples']) if d == 12}
        for dcode, col in ((8, 'k'), (4, 'grey'), (0, 'purple')):
            acc, n = np.zeros(t.size), 0
            for b, d, s in zip(a['bunch'], a['det'], a['samples']):
                if d != dcode or b not in pk:
                    continue
                x = s.astype(float)
                x = (x - np.median(x[9000:11000])) * (1 if d <= 3 else -1)
                o = pk[b]
                acc += x[o + t[0]:o + t[-1] + 1]
                n += 1
            if n:
                acc /= n
                ax[0].plot(tt, acc / acc[2000:2600].max(), color=col, lw=1, ls='--',
                           label=f'{DETS[dcode]} ch1 (n={n})')
    for a_ in ax:
        a_.set_xlabel('time relative to the PKUP peak (ns)')
        a_.grid(alpha=.3)
    ax[0].set_xlim(-1800, -1300)
    ax[0].set_ylabel('normalised signal')
    ax[0].set_title('Leading edges, 224709')
    ax[0].legend(fontsize=7)
    vals = per[:, 2]
    ax[1].hist(vals[np.isfinite(vals)], bins=np.arange(-1800, -1550, 2), histtype='step',
               label='strip, 10 % of early max, per bunch')
    for d in sc:
        ax[1].axvline(sc[d]['t10'], color='k' if d.startswith('LIQ') else
                      ('grey' if d.startswith('PSS') else 'purple'), lw=.8)
    ax[1].set_title('Per-bunch strip onset; vertical lines: scintillator 10 % edges')
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'timing_leading_edge.png', dpi=130)
    plt.close(fig)
    for d, v in sc.items():
        print(d, v['n'], {k: round(v[k], 1) for k in ('t2', 't5', 't10', 't20', 't50', 't10_spread', 't_abs10')})
    print('pkup', res['pkup_consistency_ns'])
    for r in res_planes:
        print(r['drift'], r['resist'], r['cls'], {k: round(r[k], 1) for k in ('t2', 't5', 't10', 't20', 't50', 't_extrap', 't_5sigma', 'early_max_mV')})
    print(json.dumps({k: res[k] for k in ('strip_summary_ns', 'strip_per_bunch_t10', 'comparison')}, indent=1))
    print('walk', res['strip_t10_walk_ded_minus_par_ns']['median'])
    print('HIGH-STAT (quoted):', json.dumps(res['strip_high_stat'], indent=1))


if __name__ == '__main__':
    main()
