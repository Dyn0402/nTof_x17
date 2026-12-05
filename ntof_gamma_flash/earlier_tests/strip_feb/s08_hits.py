#!/usr/bin/env python
"""s08_hits.py -- single pulses after the flash on the strip channels MGAS1 and MGAS4 (runs 223009+223011)
and on MGAS2/MGAS3, as a rate per bunch per microsecond against the time after the flash onset.

Three sources, one threshold per channel (the DAQ zero-suppression threshold read from MODH):
  1.5-16 us after onset : 1-ns samples of the always-kept block (local maxima of the 5-ns smoothed trace)
  18-100 us (MGAS1/4)   : NOT AVAILABLE. The 100-us blocks are 99 999 samples long and s01 kept their
                          30-100 us part only for 100 000-sample blocks, so this range was not extracted.
  100 us-20 ms (MGAS1/4), 18 us-20 ms (MGAS2/3): the zero-suppressed blocks (one block = one pulse or a pile-up)
Rates are given for two amplitude cuts: the ZS threshold and 3 x the ZS threshold. Just above the ZS threshold
the late rate is flat in time (noise triggers), so the 3x cut is the physics one.
The time after the flash t gives the neutron energy E(t) for L = 19.5 m. Writes results/hits.json and
fig/hits_rate.png and fig/hits_amp_vs_t.png."""
import sys, os, json, numpy as np
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_ext, MV_PER_COUNT, FIG, RES, tof_energy_eV

THR_COUNTS = {1: 300, 2: 233, 3: 254, 4: 2289}   # baseline - ZS threshold in MODH (223009)
ONSET_BLOCK = 11650                                # flash onset in the block (PKUP 13342 - 1690)
T_MIN_NS = {223009: 1772045400e9}


def peaks(ys, thr, lo, hi, sep=100):
    c = np.where((ys[1:-1] > thr) & (ys[1:-1] >= ys[:-2]) & (ys[1:-1] > ys[2:]))[0] + 1
    c = c[(c >= lo) & (c < hi)]
    out, last = [], -10 ** 9
    for p in c:
        if p - last < sep:
            if out and ys[p] > out[-1][1]:
                out[-1] = (p, ys[p])
            continue
        out.append((p, ys[p])); last = p
    return out


def main():
    runs = [223009, 223011]
    edges = np.logspace(np.log10(1.5e3), np.log10(2e7), 45)     # ns after onset
    res = {}
    CUT_X = 3.0
    figr, axr = plt.subplots(figsize=(9, 6))
    figa, axa = plt.subplots(1, 2, figsize=(13, 5))
    for c in (1, 4, 2, 3):
        times, amps, nb = [], [], 0
        for run in runs:
            d = load_ext(run)
            keep = d['t_ns'] > T_MIN_NS.get(run, 0)
            ev_keep = set(d['event'][keep].tolist()); nb += keep.sum()
            x = d[f'mg{c}'][keep, :29990].astype(np.float64)
            b = np.median(x[:, 8000:11300], 1)
            onset = ONSET_BLOCK + np.round(d['pk_t'][keep] - 13342).astype(int)
            base_by_ev = dict(zip(d['event'][keep].tolist(), b))
            for k in range(len(x)):
                ys = uniform_filter1d(b[k] - x[k], 5)
                for p, a in peaks(ys, THR_COUNTS[c], onset[k] + 1500, 29900):
                    times.append(p - onset[k]); amps.append(a)
            if c in (1, 4):
                L = d[f'mgl{c}'][keep]
                for k in range(len(L)):
                    yl = b[k] - L[k]
                    for p, a in peaks(yl, THR_COUNTS[c], 0, 7000, sep=10):
                        tt = 30000 + 10 * p - onset[k]
                        if tt < 29900 - onset[k] + 10:
                            continue
                        times.append(tt); amps.append(a)
            z = d[f'zs{c}']
            if len(z):
                okz = np.array([e in base_by_ev for e in z[:, 0]])
                z = z[okz]
                bz = np.array([base_by_ev[e] for e in z[:, 0]])
                tz = z[:, 4] - ONSET_BLOCK
                lim = 100000 if c in (1, 4) else 30000
                s = z[:, 1] >= lim - 300
                times += list(tz[s]); amps += list(bz[s] - z[s, 3])
        times = np.array(times); amps = np.array(amps) * MV_PER_COUNT[c]
        hi = amps > CUT_X * THR_COUNTS[c] * MV_PER_COUNT[c]
        h3, _ = np.histogram(times[hi], edges)
        h, _ = np.histogram(times, edges)
        ctr0 = np.sqrt(edges[1:] * edges[:-1])
        if c in (1, 4):                      # 18-100 us not extracted for the 100-us-block channels
            gap = (edges[1:] > 18000) & (edges[:-1] < 100000)
            h[gap] = 0; h3[gap] = 0
        rate = h / nb / (np.diff(edges) * 1e-3)     # per bunch per us
        ctr = np.sqrt(edges[1:] * edges[:-1])
        res[f'MGAS{c}'] = dict(n_bunches=int(nb), thr_mV=THR_COUNTS[c] * MV_PER_COUNT[c], t_center_us=(ctr / 1e3).tolist(),
                               E_center_eV=tof_energy_eV(ctr).tolist(), rate_per_bunch_per_us=rate.tolist(), counts=h.tolist(),
                               rate_3xthr=(h3 / nb / (np.diff(edges) * 1e-3)).tolist(), counts_3xthr=h3.tolist(),
                               median_amp_mV=[float(np.median(amps[(times >= a) & (times < b2)])) if ((times >= a) & (times < b2)).sum() else None
                                              for a, b2 in zip(edges[:-1], edges[1:])])
        ok = h > 0
        axr.loglog(ctr[ok] / 1e3, rate[ok], 'o:', ms=2, lw=.6, label=f'MGAS{c} (> {THR_COUNTS[c] * MV_PER_COUNT[c]:.1f} mV)')
        r3 = h3 / nb / (np.diff(edges) * 1e-3); ok3 = h3 > 0
        axr.loglog(ctr[ok3] / 1e3, r3[ok3], 'o-', ms=3, label=f'MGAS{c} (> {CUT_X * THR_COUNTS[c] * MV_PER_COUNT[c]:.1f} mV)')
        if c in (1, 4):
            ax = axa[0 if c == 1 else 1]
            ax.loglog(times / 1e3, amps, ',', alpha=.3)
            ax.set_xlabel('us after flash onset'); ax.set_ylabel('pulse height (mV)'); ax.set_title(f'MGAS{c}')
    axr.set_xlabel('time after the flash onset (us)'); axr.set_ylabel('pulses per bunch per us'); axr.legend(fontsize=8)
    for tt in (2, 10, 100, 1000, 10000):
        axr.annotate(f'{tof_energy_eV(tt * 1e3) / 1e6:.3g} MeV', (tt, axr.get_ylim()[1]), fontsize=7, ha='center', va='top')
    figr.tight_layout(); figr.savefig(f'{FIG}/hits_rate.png', dpi=90)
    figa.tight_layout(); figa.savefig(f'{FIG}/hits_amp_vs_t.png', dpi=90)
    json.dump(res, open(f'{RES}/hits.json', 'w'), indent=1)
    for c in res:
        r = res[c]
        print(c, r['n_bunches'], 'thr', round(r['thr_mV'], 1))
        for t_, e_, rt, n_, am, r3, n3 in zip(r['t_center_us'], r['E_center_eV'], r['rate_per_bunch_per_us'], r['counts'],
                                              r['median_amp_mV'], r['rate_3xthr'], r['counts_3xthr']):
            if n_:
                print(f'   t {t_:9.2f} us  E {e_ / 1e6:9.4f} MeV  rate {rt:.3e} n {n_:6d}  med amp {am:.1f} mV | 3x thr: rate {r3:.3e} n {n3}')


if __name__ == '__main__':
    main()
