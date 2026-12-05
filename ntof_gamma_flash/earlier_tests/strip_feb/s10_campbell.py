#!/usr/bin/env python
"""s10_campbell.py -- granularity of the flash charge on one strip (Campbell's theorem), as in strip_waveform t03.

For a sum of independent deposits, var = N<q^2> and mean = N<q>, so q_eff = var/mean = <q^2>/<q> and
N_eff = mean^2/var. The variance is taken after removing the part linear in the bunch intensity (PKUP
amplitude in 223009/11, BCT intensity in 223049) and after subtracting the electronic-noise variance of an
equal window before the flash. If q_eff is the same in two intensity classes, the fluctuations come from
independent deposits; if 1/N_eff is the same, they come from a common-mode fluctuation.

Raw runs 223009+223011: MGAS1 and MGAS4, flash window [-1720, -770] ns after PKUP (950 ns), noise window
[-3000, -2050] ns; the same is done in an early window [-1720, -1480] and a bulk window [-1480, -770].
q_eff is compared with the charge of isolated single pulses 1.5-16 us after the flash in the same channel
(integrated over [-100, +600] ns around their peak).
Run 223049: MGAS_2, window 11.6-14.0 us of the n_TOF window, noise window 10.0-11.5 us (1.5 us, scaled).
Writes results/campbell.json."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG, RES, BASE, MV_PER_COUNT, fc_per_count_ns, load_ext
from s07_raw_flash import load_aligned, WIN, CLASSES
from s05_response import find_isolated


def campbell(q, A, qn):
    a = A - A.mean()
    beta = (a * (q - q.mean())).sum() / (a ** 2).sum()
    r = q - q.mean() - beta * a
    var = r.var(ddof=2) - qn.var(ddof=1)
    m = q.mean()
    return dict(n=int(len(q)), mean=float(m), var=float(var), q_eff=float(var / m), inv_Neff=float(var / m ** 2),
                N_eff=float(m ** 2 / var) if var > 0 else None, intensity_share_of_var=float(1 - r.var() / q.var()))


def boot(q, A, qn, nb=300, seed=1):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        i = rng.integers(0, len(q), len(q)); j = rng.integers(0, len(qn), len(qn))
        out.append(campbell(q[i], A[i], qn[j])['q_eff'])
    return float(np.std(out))


def main():
    res = {}
    Y, CL, M = load_aligned([223009, 223011], chans=(1, 4))
    t = np.arange(*WIN)
    def sl(a, b): return slice(a - WIN[0], b - WIN[0])
    wins = {'full': (-1720, -770), 'early': (-1720, -1480), 'bulk': (-1480, -770)}
    for c in (1, 4):
        fc = fc_per_count_ns(c) / 1000.0     # pC per count.ns (into 50 ohm at the digitiser)
        # isolated pulses: charges in the same units
        qiso = []
        for run in (223009, 223011):
            d = load_ext(run)
            x = d[f'mg{c}'][:, :29990].astype(np.float64); b = np.median(x[:, 8000:11300], 1); y = b[:, None] - x
            noise = x[:, 8000:11300].std(1)
            for k, p, pk, seg in find_isolated(y, 13200, 29990, noise):
                qiso.append(seg[300 - 100:300 + 600].sum())
        qiso = np.array(qiso)
        res[f'MGAS{c}_isolated'] = dict(n=int(len(qiso)), mean_pC=float(qiso.mean() * fc), median_pC=float(np.median(qiso) * fc),
                                        q2_over_q_pC=float((qiso ** 2).mean() / qiso.mean() * fc))
        for cl, users in CLASSES.items():
            s = np.isin(M['user'], users) & ~CL[c]
            for wn, (a, b) in wins.items():
                L = b - a
                q = Y[c][s][:, sl(a, b)].sum(1).astype(np.float64)
                qn = Y[c][s][:, sl(-3000, -3000 + L)].sum(1).astype(np.float64)
                r = campbell(q, M['pk_amp'][s].astype(np.float64), qn)
                r['q_eff_err'] = boot(q, M['pk_amp'][s].astype(np.float64), qn)
                r['mean_pC'] = r['mean'] * fc; r['q_eff_pC'] = r['q_eff'] * fc; r['q_eff_err_pC'] = r['q_eff_err'] * fc
                r['q_eff_over_isolated_mean'] = r['q_eff'] / qiso.mean()
                r['q_eff_over_isolated_q2q'] = r['q_eff'] / ((qiso ** 2).mean() / qiso.mean())
                r['n_clipped_excluded'] = int((np.isin(M['user'], users) & CL[c]).sum())
                res[f'MGAS{c}_{cl}_{wn}'] = r
    # run 223049, per plateau
    d = np.load(f'{BASE}/cache/run223049.npz', allow_pickle=True)
    x = d['wf'][:, :-1].astype(np.float64); b = np.median(x[:, :1500], 1); y = b[:, None] - x
    rr = np.round(d['resist'] / 10) * 10; dr = np.round(d['drift'] / 100) * 100
    ok = (d['tsince'] > 60) & np.isfinite(d['resist']) & np.isfinite(d['bct'])
    fc2 = fc_per_count_ns(2) / 1000.0
    q = y[:, 1600:4000].sum(1); qn = y[:, 0:1500].sum(1) * (2400 / 1500)
    for r_ in (530, 540, 550):
        for dd in (1000, 500):
            for cl in ('D', 'P'):
                s = ok & (rr == r_) & (dr == dd) & (d['cls'] == cl)
                if s.sum() < 8:
                    continue
                o = campbell(q[s], d['bct'][s], qn[s] / np.sqrt(2400 / 1500))
                o['mean_pC'] = o['mean'] * fc2; o['q_eff_pC'] = o['q_eff'] * fc2
                res[f'r223049_{r_}_{dd}_{cl}'] = o
    json.dump(res, open(f'{RES}/campbell.json', 'w'), indent=1)
    for k, v in res.items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == '__main__':
    main()
