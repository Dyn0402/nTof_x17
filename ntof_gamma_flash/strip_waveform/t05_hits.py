#!/usr/bin/env python3
"""Part 5: individual pulses after the flash on the bare strip.

Two populations, run 224709 (and the July runs for the zero-suppressed part):

 (a) inside the un-suppressed 30-us block, 1.6-16 us after the gamma flash: pulses found on
     the bunch trace minus the smoothed mean trace of its (plateau, class) -- this removes
     the flash tail and the AC return. Peak of the 9-ns boxcar above THR_MV, charge =
     integral over [-40, +110] ns minus a local baseline. Neutron energy from the time of
     flight with the arrival delayed by the (unknown) drift time: t_dep = t_obs - T/2 +- T/2.
 (b) zero-suppressed blocks, 30 us - 20 ms (August: only block summaries exist; July: the
     blocks themselves). Rate per bunch per ms; the beam-off run 224325 is the null.

The charge of each pulse is also expressed as a fraction of the sag-free flash amplitude
A of its plateau (shape fit), which removes the gain. The charge delivered per us by
these pulses is compared with the deposition-time profile D(t) of the shape fit over the
same window, and extrapolated (power law in t) into 0.26-4 us.

Writes results/hits.json, figures hits_*.png.

usage: t05_hits.py [--data DIR] [--fit VARIANT]
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

from common import Aug, data_dir, fig_dir, RESULTS, MV_PER_COUNT_AUG, FC_PER_COUNT_NS_AUG, \
    MV_PER_COUNT_JUL, T_GAMMA_NS, L_FLIGHT_M

THR_MV = 8.0
T_REF = -1740.0            # scintillator flash onset relative to the PKUP peak (t01)


def energy_eV(t_flight_us):
    return (72.3 * L_FLIGHT_M / np.asarray(t_flight_us)) ** 2


def find_pulses(x, lo, hi, thr):
    xs = uniform_filter1d(x, 9)
    seg = xs[lo:hi]
    c = np.flatnonzero((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] > thr)) + 1 + lo
    out = []
    last = -10 ** 9
    for k in c:
        if k - last < 60:          # merge maxima closer than 60 ns into one pulse
            if xs[k] > xs[out[-1][0]]:
                out[-1] = (k,)
            continue
        out.append((k,))
        last = k
    res = []
    for (k,) in out:
        if k - 300 < 0 or k + 200 > x.size:
            continue
        base = np.median(x[k - 300:k - 60])
        q = (x[k - 40:k + 110] - base).sum()
        res.append((k, xs[k] - base, q))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    ap.add_argument('--fit', default='uniform_gamma_max530')
    a = ap.parse_args()
    D = data_dir(a.data)
    FIG = fig_dir(D)
    A = Aug(D)
    S = json.load(open(RESULTS / f'shape_fit_{a.fit}.json'))
    Tdr = {int(k): v for k, v in S['T_ns'].items()}
    # sag-free amplitude per plateau (all-plateau fit if the chosen fit lacks some plateaus)
    Sall = json.load(open(RESULTS / 'shape_fit_uniform_gamma.json'))
    Apl = {int(k): v for k, v in Sall['A_pC'].items()}
    pk_ref, gam = Sall['pk_ref'], Sall['gamma']

    # ------------------------------------------------------------ (a) in-block pulses
    dev = A.dev
    rows = []
    thr = THR_MV / MV_PER_COUNT_AUG
    nb = {}
    for i, p in enumerate(A.P):
        for cls in ('ded', 'par'):
            m = np.flatnonzero(A.sel(i, cls) & A.valid)
            if m.size < 5:
                continue
            nb[(i, cls)] = m.size
            mean = uniform_filter1d(dev[m].mean(0), 200)
            for b in m:
                x = dev[b] - mean
                o = int(A.pk_t[b])
                t_g = o + T_REF                  # gamma onset in block samples
                lo = int(t_g + 1600)             # >= 1.6 us after the flash
                hi = 29700
                for k, amp, q in find_pulses(x, lo, hi, thr):
                    rows.append((i, 0 if cls == 'ded' else 1, b, k - t_g, amp, q))
    H = np.array(rows, float)
    t_obs = H[:, 3]
    drift = np.array([A.P[int(i)]['drift'] for i in H[:, 0]])
    T = np.array([Tdr[d] for d in drift])
    t_dep = t_obs - T / 2
    t_fl_us = (t_dep + T_GAMMA_NS) / 1e3
    E = energy_eV(t_fl_us)
    qpc = H[:, 5] * FC_PER_COUNT_NS_AUG * 1e-3
    amp_mv = H[:, 4] * MV_PER_COUNT_AUG
    Aw = np.array([Apl[int(i)] * (A.pk[int(b)] / pk_ref) ** gam for i, b in zip(H[:, 0], H[:, 2])])
    qfrac = qpc / Aw
    res = dict(threshold_mV=THR_MV, n_pulses=int(len(H)), fit=a.fit)

    # rate and charge per bunch per us vs time, per gain group
    edges = np.array([1.6, 2, 2.5, 3.2, 4, 5, 6.5, 8, 10, 12.5, 16]) * 1e3
    groups = {'500-530': (500, 530), '535-550': (535, 550), '555-570': (555, 570)}
    out_rate = {}
    for gname, (vlo, vhi) in groups.items():
        sel_pl = [i for i, p in enumerate(A.P) if vlo <= p['resist'] <= vhi]
        nbun = sum(v for (i, c), v in nb.items() if i in sel_pl)
        Asum = sum(Apl[i] * v for (i, c), v in nb.items() if i in sel_pl)   # sum of sag-free A (pC)
        m = np.isin(H[:, 0], sel_pl)
        h, _ = np.histogram(t_obs[m], edges)
        hq, _ = np.histogram(t_obs[m], edges, weights=qpc[m])
        w = np.diff(edges) / 1e3
        out_rate[gname] = dict(
            n_bunch=int(nbun), t_lo_us=(edges[:-1] / 1e3).tolist(), t_hi_us=(edges[1:] / 1e3).tolist(),
            rate_per_bunch_per_us=(h / nbun / w).tolist(),
            charge_frac_of_A_per_us=(hq / Asum / w).tolist(),
            median_q_frac=float(np.median(qfrac[m])) if m.any() else None,
            median_q_pC=float(np.median(qpc[m])) if m.any() else None)
    res['in_block'] = out_rate

    # D(t) of the shape fit in the same windows, for comparison (fraction of A per us)
    de = np.array(S['d_edges_rel_tref'])
    w = np.array(S['D_weights_0'])

    def D_in(lo, hi):
        f = 0.0
        for j in range(len(w)):
            ov = max(0.0, min(de[j + 1], hi) - max(de[j], lo))
            f += w[j] * ov / (de[j + 1] - de[j])
        return f
    res['D_fit_frac_per_us'] = [D_in(lo, hi) / ((hi - lo) / 1e3) for lo, hi in zip(edges[:-1], edges[1:])]

    # power-law extrapolation of the hit charge rate into the first microseconds,
    # using the cleanest group (highest gain has the lowest relative threshold)
    g = out_rate['555-570']
    tc = np.sqrt(np.array(g['t_lo_us']) * np.array(g['t_hi_us']))
    y = np.array(g['charge_frac_of_A_per_us'])
    ok = y > 0
    sl, ic = np.polyfit(np.log(tc[ok]), np.log(y[ok]), 1)
    def integ(t0, t1):
        if abs(sl + 1) < 1e-6:
            return np.exp(ic) * np.log(t1 / t0)
        return np.exp(ic) * (t1 ** (sl + 1) - t0 ** (sl + 1)) / (sl + 1)
    res['extrapolation'] = dict(
        power_law_index=float(sl), group='555-570',
        frac_of_A_0p4_1p5us=float(integ(0.4, 1.5)), frac_of_A_1p5_4us=float(integ(1.5, 4.0)),
        frac_of_A_0p26_4us=float(integ(0.26, 4.0)),
        D_fit_0p4_1p5us=float(D_in(400, 1500)), D_fit_1p5_4us=float(D_in(1500, 4000)),
        caveat='hits above threshold only; the pulse charge is sagged by the flash charge still on the '
               'resistive layer; the drift time blurs t at the 0.4 us level')

    # spectra
    res['q_frac_percentiles'] = {g_: [float(v) for v in np.percentile(qfrac[np.isin(H[:, 0], [i for i, p in enumerate(A.P) if vlo <= p['resist'] <= vhi])], [10, 50, 90])]
                                 for g_, (vlo, vhi) in groups.items()}
    res['energy_range_eV'] = [float(E.min()), float(E.max())]

    # ------------------------------------------------------------ (b) ZS blocks
    z = A.raw['zs']
    row_of = np.full(len(A.raw['bunch']), -1)
    row_of[A.ev] = np.arange(len(A.ev))
    r = row_of[z[:, 0].astype(int)]
    ok = (r >= 0)
    zt = z[ok, 1] / 1e6
    zr = r[ok]
    zedges = np.array([0.03, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20])
    zs_aug = {}
    for gname, (vlo, vhi) in groups.items():
        sel_pl = [i for i, p in enumerate(A.P) if vlo <= p['resist'] <= vhi]
        m = np.isin(A.plat[zr], sel_pl) & A.valid[zr]
        nbun = int(np.isin(A.plat, sel_pl).sum())
        h, _ = np.histogram(zt[m], zedges)
        zs_aug[gname] = dict(rate_per_bunch_per_ms=(h / nbun / np.diff(zedges)).tolist(), n_bunch=nbun)
    res['zs_224709'] = dict(t_edges_ms=zedges.tolist(), groups=zs_aug)
    res['zs_224709_note'] = ('August ZS threshold is ~10x coarser in mV than July; only block summaries '
                             'were extracted (peak, integral).')
    jul = {}
    for run, live in ((224327, 'MMA'), (224325, 'MMA'), (224302, 'MMB')):
        d = np.load(D / 'july' / f'mm_{run}.npz')
        zz = d[f'zs_{live}']
        pk = d['pkup'][:, 0]
        nbun = len(pk)
        t_ms = zz[:, 1] / 1e6
        amp = zz[:, 4] * MV_PER_COUNT_JUL[live]
        h, _ = np.histogram(t_ms, zedges)
        hb, _ = np.histogram(t_ms[amp > 4.0], zedges)
        jul[str(run)] = dict(n_bunch=nbun, rate_per_bunch_per_ms=(h / nbun / np.diff(zedges)).tolist(),
                             rate_above_4mV=(hb / nbun / np.diff(zedges)).tolist(),
                             amp_mV_percentiles=[float(v) for v in np.percentile(amp, [10, 50, 90, 99])])
    res['zs_july'] = jul

    with open(RESULTS / 'hits.json', 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ('zs_july',)}, indent=1)[:6000])
    print(json.dumps(res['zs_july'], indent=1))

    # ------------------------------------------------------------ figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for gname, col in zip(groups, ('C0', 'C2', 'C3')):
        g = out_rate[gname]
        tc = np.sqrt(np.array(g['t_lo_us']) * np.array(g['t_hi_us']))
        ax[0].loglog(tc, g['rate_per_bunch_per_us'], 'o-', color=col, label=f'resist {gname} V')
        ax[1].loglog(tc, g['charge_frac_of_A_per_us'], 'o-', color=col, label=f'hits, resist {gname} V')
    tc = np.sqrt(edges[:-1] * edges[1:]) / 1e3
    ax[1].loglog(tc, res['D_fit_frac_per_us'], 'k--', label=f'D(t) of the shape fit ({a.fit})')
    tt = np.logspace(np.log10(0.26), np.log10(16), 50)
    ax[1].loglog(tt, np.exp(ic) * tt ** sl, ':', color='C3', label=f'power law t^{sl:.2f} (extrapolation)')
    for a_ in ax[:2]:
        a_.set_xlabel('time after the flash onset (us)')
        a_.grid(alpha=.3, which='both')
        sec = a_.secondary_xaxis('top', functions=(lambda t: energy_eV(np.maximum(t, 1e-3)) / 1e3,
                                                   lambda e: 72.3 * L_FLIGHT_M / np.sqrt(np.maximum(e, 1e-9) * 1e3)))
        sec.set_xlabel('neutron energy (keV), no drift correction')
    ax[0].set_ylabel(f'pulses above {THR_MV:.0f} mV per bunch per us')
    ax[1].set_ylabel('pulse charge / sag-free flash charge A, per us')
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=7)
    for gname, col in zip(groups, ('C0', 'C2', 'C3')):
        sel_pl = [i for i, p in enumerate(A.P) if groups[gname][0] <= p['resist'] <= groups[gname][1]]
        m = np.isin(H[:, 0], sel_pl)
        ax[2].hist(qfrac[m], bins=np.logspace(-4, -0.5, 40), histtype='step', color=col, density=True,
                   label=f'resist {gname} V (n={m.sum()})')
    ax[2].set_xscale('log')
    ax[2].set_yscale('log')
    ax[2].set_xlabel('pulse charge / sag-free flash charge A')
    ax[2].set_ylabel('density')
    ax[2].legend(fontsize=8)
    ax[2].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(FIG / 'hits_in_block.png', dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    zc = np.sqrt(zedges[:-1] * zedges[1:])
    for gname, col in zip(groups, ('C0', 'C2', 'C3')):
        ax.loglog(zc, zs_aug[gname]['rate_per_bunch_per_ms'], 'o-', color=col, label=f'224709, resist {gname} V')
    for run, col in (('224327', 'C1'), ('224302', 'C4'), ('224325', 'grey')):
        ax.loglog(zc, jul[run]['rate_above_4mV'], 's--', color=col, label=f'{run} (> 4 mV)')
    ax.set_xlabel('time after PKUP (ms)')
    ax.set_ylabel('ZS blocks per bunch per ms')
    ax.grid(alpha=.3, which='both')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'hits_zs_rate.png', dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()
