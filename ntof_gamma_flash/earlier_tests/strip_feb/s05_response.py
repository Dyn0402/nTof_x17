#!/usr/bin/env python
"""s05_response.py -- single-deposit response of each strip channel from isolated pulses after the flash.

Raw runs 223009/223011 (MGAS1, MGAS4; and MGAS2/3 for reference) and the local run 223049 (MGAS_2).
A pulse is a local maximum of the 5-ns smoothed, baseline-subtracted trace above THR_SIGMA x noise, found
in the always-kept block at least 1.5 us after the flash onset. It is kept if nothing in [-300,-60] and
[+250,+700] ns around it exceeds 25 % of its height. The average of the pulses normalised to their peak
is h(t). The narrowest 20 % (by FWHM) give the "fast" response, an upper bound on the electronics alone.
Writes results/response_<run>_<ch>.npz and results/response.json; figure fig/response.png."""
import sys, os, json, numpy as np
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_ext, MV_PER_COUNT, FIG, RES, BASE

THR_SIGMA = 10.0
PRE, POST = 300, 1000


def fwhm(m):
    i = np.argmax(m); h = m[i] / 2
    a = i
    while a > 0 and m[a] > h: a -= 1
    b = i
    while b < len(m) - 1 and m[b] > h: b += 1
    return b - a


def find_isolated(y, t_lo, t_hi, noise):
    out = []
    for k in range(len(y)):
        ys = uniform_filter1d(y[k], 5)
        thr = THR_SIGMA * noise[k]
        cand = np.where((ys[1:-1] > thr) & (ys[1:-1] >= ys[:-2]) & (ys[1:-1] > ys[2:]))[0] + 1
        cand = cand[(cand > t_lo + PRE) & (cand < t_hi - POST)]
        last = -10 ** 9
        for p in cand:
            if p - last < 100:
                continue
            if ys[p] < ys[max(p - 50, 0):p + 50].max():
                continue
            last = p
            pre = ys[p - PRE:p - 60]; post = ys[p + 250:p + 700]
            if pre.max() > 0.25 * ys[p] or post.max() > 0.25 * ys[p] or pre.min() < -0.25 * ys[p]:
                continue
            seg = y[k, p - PRE:p + POST].astype(np.float64)
            out.append((k, p, ys[p], seg))
    return out


def summarise(segs, peaks, label):
    S = np.array([s / pk for s, pk in zip(segs, peaks)])
    m = S.mean(0)
    fw = np.array([fwhm(uniform_filter1d(s, 3)) for s in S])
    fast = S[fw <= np.percentile(fw, 20)].mean(0)
    t = np.arange(-PRE, POST)
    def rise(mm):
        return int(np.where(mm > 0.9)[0][0] - np.where(mm > 0.1)[0][0])
    res = dict(label=label, n=len(S), fwhm_ns=int(fwhm(m)), rise1090_ns=rise(m), area_over_peak_ns=float(m[PRE - 100:PRE + 600].sum()),
               fast_fwhm_ns=int(fwhm(fast)), fast_rise1090_ns=rise(fast), fast_area_over_peak_ns=float(fast[PRE - 100:PRE + 600].sum()),
               fwhm_pct_10_50_90=[float(x) for x in np.percentile(fw, [10, 50, 90])],
               tail_300_1000_over_area=float(m[PRE + 300:].sum() / m[PRE - 100:PRE + 600].sum()),
               peak_counts_pct_10_50_90=[float(x) for x in np.percentile(peaks, [10, 50, 90])])
    return t, m, fast, res


def main():
    out = {}
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for j, (run, c) in enumerate([(223009, 1), (223009, 4), (223011, 1), (223011, 4), (223009, 2), (223049, 2)]):
        if run == 223049:
            d = np.load(f'{BASE}/cache/run223049.npz', allow_pickle=True)
            x = d['wf'][:, :-1].astype(np.float64); b = np.median(x[:, :1500], 1); y = b[:, None] - x
            noise = x[:, :1500].std(1); t_lo, t_hi = 3500, 14999      # flash onset ~1800 in this array
        else:
            d = load_ext(run)
            x = d[f'mg{c}'][:, :29990].astype(np.float64); b = np.median(x[:, 8000:11300], 1); y = b[:, None] - x
            noise = x[:, 8000:11300].std(1); t_lo, t_hi = 13200, 29990  # flash onset ~11650
        iso = find_isolated(y, t_lo, t_hi, noise)
        if len(iso) < 5:
            print(run, c, 'too few', len(iso)); continue
        t, m, fast, res = summarise([s for *_, s in iso], [p for _, _, p, _ in iso], f'{run}_MGAS{c}')
        mvc = MV_PER_COUNT[c]
        res['peak_mV_median'] = float(np.median([p for _, _, p, _ in iso]) * mvc)
        res['charge_pC_median_into50ohm'] = float(np.median([s[PRE - 100:PRE + 600].sum() for *_, s in iso]) * mvc * 1e-3 / 50 * 1e-9 * 1e12)
        out[res['label']] = res
        np.savez(f'{RES}/response_{run}_MGAS{c}.npz', t=t, h=m, h_fast=fast)
        print(json.dumps(res))
        ax = axs.flat[j]
        ax.plot(t, m, 'k', label=f'mean of {len(iso)}'); ax.plot(t, fast, 'C1', label='narrowest 20 %')
        ax.axhline(0, color='gray', lw=.5); ax.set_xlim(-200, 800); ax.set_title(f'{run} MGAS{c}: FWHM {res["fwhm_ns"]} ns')
        ax.set_xlabel('ns from peak'); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f'{FIG}/response.png', dpi=90)
    json.dump(out, open(f'{RES}/response.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
