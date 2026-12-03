#!/usr/bin/env python3
"""Part 3: granularity of the flash charge from bunch-to-bunch fluctuations (Campbell).

For a sum of independent deposits with Poisson multiplicity, var(Q) = N <q^2> and
mean(Q) = N <q>, so q_eff = var/mean = <q^2>/<q> and N_eff = mean^2/var.

Per (plateau, intensity class), per bunch, from the trace aligned on its PKUP peak with
a per-bunch baseline (median of [-3000, -1800] ns before PKUP):
  * slice charges: 100-ns slices on [-1760, -260] ns (the pulse) and three tail slices
    [-260, 240], [240, 1240], [1240, 3240] ns;
  * the same slices shifted by -8000 ns (pre-flash, no signal, same baseline recipe)
    give the electronic-noise covariance, which is subtracted;
  * proton-intensity jitter: each slice is regressed on the bunch's PKUP amplitude and
    the PKUP-correlated part removed; a linear trend in wall-clock time within the
    plateau is removed the same way (stationarity);
  * the gain sag (negative feedback) is undone to first order with the factor
    (1 + kappa)^2 on the variance, kappa = sag coefficient of that waveform from the
    shape fit (dQ_out/dQ_in = 1/(1 + kappa F); applied with F = 1 for the total and
    with the slice's own cumulative F for the slices).

Outputs results/fluct_224709.json and figures fluct_*.png.

usage: t03_fluct.py [--data DIR] [--fit VARIANT]
"""
import argparse
import json
import pickle

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import Aug, data_dir, fig_dir, RESULTS, FC_PER_COUNT_NS_AUG

E_PC = 1.602176634e-7          # electron charge in pC
IMG = 0.85 * 0.5               # image fraction on the comb (brief)

SL = [(-1760 + 100 * j, -1660 + 100 * j) for j in range(15)] + [(-260, 240), (240, 1240), (1240, 3240)]
SHIFT = -8000
BASE = (-3000, -1800)


def slice_charges(dev, o, shift=0):
    """Slice charges (pC) of one bunch, PKUP sample o."""
    b0 = o + BASE[0] + shift
    base = np.median(dev[b0:b0 + (BASE[1] - BASE[0])])
    out = np.empty(len(SL))
    for j, (a, b) in enumerate(SL):
        out[j] = (dev[o + a + shift:o + b + shift] - base).sum()
    return out * FC_PER_COUNT_NS_AUG * 1e-3


def regress_out(X, z):
    """Remove the part of each column of X linear in z (z centred)."""
    zc = z - z.mean()
    if np.allclose(zc, 0):
        return X - X.mean(0), np.zeros(X.shape[1])
    b = (zc @ (X - X.mean(0))) / (zc @ zc)
    return X - X.mean(0) - np.outer(zc, b), b


def analyse_group(A, m, kappa=None, Fcum=None):
    rows = np.flatnonzero(m)
    Q = np.array([slice_charges(A.dev[b], int(A.pk_t[b])) for b in rows])
    N = np.array([slice_charges(A.dev[b], int(A.pk_t[b]), SHIFT) for b in rows])
    pk = A.pk[rows]
    ts = A.secs[rows].astype(float)
    mu = Q.mean(0)
    # remove intensity jitter and time trend (sequentially; both are small)
    R1, b_pk = regress_out(Q, pk)
    R2, b_t = regress_out(R1, ts)
    Nr, _ = regress_out(N, ts)
    C = np.cov(R2.T, ddof=3)
    Cn = np.cov(Nr.T, ddof=2)
    Craw = np.cov(Q.T)
    Cs = C - Cn
    tot = slice(0, len(SL))
    pulse = slice(0, 15)
    out = dict(n=int(rows.size), pk_mean=float(pk.mean()), pk_rel_sd=float(pk.std() / pk.mean()),
               mu=mu.tolist(), C=Cs.tolist(), Cnoise=Cn.tolist())
    for name, s in (('pulse', pulse), ('all', tot)):
        mean = mu[s].sum()
        var_raw = Craw[s, s].sum()
        var_after_pk = np.cov(R1[:, s].sum(1)) if rows.size > 3 else np.nan
        var_sig = Cs[s, s].sum()
        var_noise = Cn[s, s].sum()
        expected_slope = mean / pk.mean()
        fitted_slope = b_pk[s].sum()
        d = dict(mean_pC=float(mean), var_raw=float(var_raw), var_after_pk=float(var_after_pk),
                 var_after_pk_time=float(C[s, s].sum()), var_noise=float(var_noise),
                 var_signal=float(var_sig), pk_slope_fit_over_expected=float(fitted_slope / expected_slope),
                 q_eff_pC=float(var_sig / mean), N_eff=float(mean ** 2 / var_sig) if var_sig > 0 else None)
        if kappa is not None:
            corr = (1 + kappa) ** 2
            d['q_eff_sagcorr_pC'] = float(var_sig * corr / (mean * (1 + kappa) * np.log1p(kappa) / kappa))
            d['N_eff_sagcorr'] = float((mean * (1 + kappa) * np.log1p(kappa) / kappa) ** 2 / (var_sig * corr))
        # split-half stationarity: q_eff in each half of the plateau
        h = rows.size // 2
        qs = []
        for part in (slice(0, h), slice(h, None)):
            Rp, _ = regress_out(Q[part][:, s].sum(1)[:, None], pk[part])
            Np = N[part][:, s].sum(1)
            qs.append(float((Rp.var(ddof=2) - Np.var(ddof=1)) / Q[part][:, s].sum(1).mean()))
        d['q_eff_halves_pC'] = qs
        d['mean_halves_pC'] = [float(Q[:h, s].sum(1).mean()), float(Q[h:, s].sum(1).mean())]
        out[name] = d
    # time-resolved: diagonal and row-sum effective deposit per slice
    diag = np.diag(Cs)
    out['q_diag_pC'] = (diag / np.where(mu > 0, mu, np.nan)).tolist()
    out['q_row_pC'] = (Cs.sum(1) / np.where(mu > 0, mu, np.nan)).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    ap.add_argument('--fit', default='uniform_self_gamma')
    a = ap.parse_args()
    D = data_dir(a.data)
    FIG = fig_dir(D)
    A = Aug(D)
    # sag coefficients per waveform from the shape fit (if available)
    kap = {}
    try:
        S = json.load(open(RESULTS / f'shape_fit_{a.fit}.json'))
        pk_ref = S['pk_ref']
        for p, Ap in S['A_pC'].items():
            for cls in ('ded', 'par'):
                m = A.sel(int(p), cls) & A.valid
                if m.sum():
                    Aw = Ap * (A.pk[m].mean() / pk_ref) ** S['gamma']
                    kap[(int(p), cls)] = S['k_per_pC'] * Aw + S['ks_per_pC'] * Ap
    except FileNotFoundError:
        S = None
    res = dict(slices_ns_rel_pkup=SL, noise_shift_ns=SHIFT, baseline_ns=BASE, shape_fit=a.fit,
               groups=[])
    for i, p in enumerate(A.P):
        for cls in ('ded', 'par'):
            m = A.sel(i, cls) & A.valid
            if m.sum() < 10:
                continue
            g = analyse_group(A, m, kappa=kap.get((i, cls)))
            g.update(plateau=i, drift=p['drift'], resist=p['resist'], cls=cls,
                     kappa=kap.get((i, cls)))
            res['groups'].append(g)
            print(p['drift'], p['resist'], cls, g['n'],
                  'mean %.0f pC' % g['pulse']['mean_pC'],
                  'var raw/pk/pk+t/noise %.0f/%.0f/%.0f/%.0f' % (g['pulse']['var_raw'], g['pulse']['var_after_pk'],
                                                                 g['pulse']['var_after_pk_time'], g['pulse']['var_noise']),
                  'q_eff %.1f pC N_eff %.1f' % (g['pulse']['q_eff_pC'], g['pulse']['N_eff'] or np.nan),
                  'halves', [round(v, 1) for v in g['pulse']['q_eff_halves_pC']],
                  'slope fit/exp %.2f' % g['pulse']['pk_slope_fit_over_expected'],
                  'kappa', None if g['kappa'] is None else round(g['kappa'], 2), flush=True)
    with open(RESULTS / 'fluct_224709.json', 'w') as f:
        json.dump(res, f)


if __name__ == '__main__':
    main()
