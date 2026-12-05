#!/usr/bin/env python
"""s11_deposition.py -- deposition-time profile D(t) of the flash charge on the 6 mm strips, with the drift
time folded in (runs 223009+223011, MGAS1 and MGAS4, resist 520 V, drift 1000 V).

Model. A deposit made at time s at a random depth reaches the mesh after a delay uniform in [0, T], where
T = 6 mm / v_drift (Magboltz, results/magboltz_heeth.json). The strip then shows the single-deposit
response h (the narrowest 20 % of the isolated pulses, s05: this is mostly electronics). So
  mean      M(t) = sum_k D_k [B_k * U_T * h](t)        (charge weighted)
  variance  V(t) = sum_k W_k [B_k * U_T * h^2](t)      (Campbell, weighted by q^2, blind to pickup)
with B_k a box over bin k of the deposition time. D_k, W_k >= 0 are fitted by non-negative least squares to
the AC-restored mean minus the every-bunch floor (s09; tau = 1.5 us) and to V. Times are relative to t0,
the onset of the mean pulse (s09). The fit runs from t0-100 to t0+4000 ns.
Variants: T = 0.85, 1.0, 1.15 x Magboltz; tau = 0.8, 1.5, 4 us; no floor subtraction.
Writes results/deposition.json, results/deposition.csv and fig/deposition_<ch>.png."""
import sys, os, json, numpy as np, pandas as pd
from scipy.optimize import nnls
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import FIG, RES
from s07_raw_flash import load_aligned, WIN, CLASSES
from s09_shape import onset, restore

EDGES = np.array([-100, -50, 0, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 650, 800, 1000, 1300, 1700, 2200, 3000, 4000])
GAP_MM = 6.0
FIT = (-100, 4000)


def drift_time_ns(E_Vcm):
    m = json.load(open(f'{RES}/magboltz_heeth.json'))
    E = np.array([p['E_Vcm'] for p in m['points']]); v = np.array([p['v_um_per_ns'] for p in m['points']])
    o = np.argsort(E)
    return GAP_MM * 1000 / np.interp(E_Vcm, E[o], v[o])


def design(T, h, n):
    """Columns: response to a unit deposition spread uniformly over bin k, delayed uniformly over [0,T]."""
    t = np.arange(FIT[0], FIT[1])
    ker = np.convolve(np.ones(int(round(T))) / round(T), h)   # U_T * h, h starts at its own t=-PRE
    cols = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        box = np.zeros(len(t) + len(ker)); box[a - FIT[0]:b - FIT[0]] = 1.0 / (b - a)
        col = np.convolve(box, ker)[n:n + len(t)]
        cols.append(col)
    return np.array(cols).T


def main():
    T0 = drift_time_ns(1000 / 0.6)
    resp = {c: np.load(f'{RES}/response_223009_MGAS{c}.npz') for c in (1, 4)}
    Y, CL, M = load_aligned([223009, 223011], chans=(1, 4))
    F = np.load(f'{RES}/flash_223009_223011.npz')
    t = np.arange(*WIN)
    rows, plots = [], {}
    for c in (1, 4):
        r = resp[c]; th = r['t']; hf = np.clip(r['h_fast'], 0, None)
        sel = (th >= -100) & (th <= 300)              # unipolar core; the AC part is restored on the data side
        h = hf[sel] / hf[sel].sum(); h2 = hf[sel] ** 2 / (hf[sel] ** 2).sum()
        n = 100                                       # h starts 100 ns before its peak
        for cl, users in CLASSES.items():
            s = np.isin(M['user'], users) & ~CL[c]
            m = F[f'M{c}_{cl}'].astype(float); v = F[f'V{c}_{cl}'].astype(float)
            i0, _ = onset(m, m[:1000].std(), 1000)
            floor = np.percentile(Y[c][s], 10, axis=0).astype(float)
            fl = np.zeros_like(m); fl[i0:i0 + 200] = np.clip(floor[i0:i0 + 200], 0, None)
            seg = slice(i0 + FIT[0], i0 + FIT[1])
            for Tf in (0.85, 1.0, 1.15):
                T = T0 * Tf
                for tau in (800., 1500., 4000.):
                    for est in ('mean_minus_floor', 'mean', 'variance'):
                        if est == 'variance' and tau != 1500.:
                            continue
                        if est == 'variance':
                            y = uniform_filter1d(v, 3)[seg]; A = design(T, h2, n)
                        else:
                            x = restore(m - (fl if est == 'mean_minus_floor' else 0), tau, i0 - 50)
                            y = x[seg]; A = design(T, h, n)
                        sc = np.abs(y).max()
                        D, rn = nnls(A, y / sc, maxiter=5000)
                        frac = D / D.sum()
                        ctr = 0.5 * (EDGES[1:] + EDGES[:-1])
                        def f(a, b): return float(frac[(EDGES[:-1] >= a) & (EDGES[1:] <= b)].sum())
                        rows.append(dict(ch=f'MGAS{c}', cls=cl, T_ns=round(T, 1), tau_ns=tau, estimator=est,
                                         t0_ns=float(t[i0]), resid_rel=float(rn / np.linalg.norm(y / sc)),
                                         D_lt0=f(-100, 0), D_0_50=f(0, 50), D_50_400=f(50, 400), D_400_1000=f(400, 1000),
                                         D_1000_4000=f(1000, 4000), D_0_100=f(0, 100)))
                        if Tf == 1.0 and tau == 1500. and cl == 'ded':
                            plots[(c, est)] = (np.arange(*FIT), y / sc, A @ D, frac)
    df = pd.DataFrame(rows)
    df.to_csv(f'{RES}/deposition.csv', index=False)
    summ = {}
    for (ch, cl, est), g in df.groupby(['ch', 'cls', 'estimator']):
        summ[f'{ch}_{cl}_{est}'] = {k: [float(g[k].min()), float(g[k].max())] for k in
                                     ('D_lt0', 'D_0_50', 'D_0_100', 'D_50_400', 'D_400_1000', 'D_1000_4000', 'resid_rel')}
    json.dump(dict(T_drift_ns_1000V=float(T0), T_drift_ns_500V=float(drift_time_ns(500 / 0.6)), edges_ns=EDGES.tolist(),
                   ranges=summ), open(f'{RES}/deposition.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print('T(1000 V) =', T0, ' T(500 V) =', drift_time_ns(500 / 0.6))
    print(df[(df.T_ns == round(T0, 1)) & (df.tau_ns == 1500.)].round(3).to_string())
    for c in (1, 4):
        fig, axs = plt.subplots(2, 2, figsize=(14, 8))
        for j, est in enumerate(('mean_minus_floor', 'variance')):
            if (c, est) not in plots:
                continue
            tt, y, yf, frac = plots[(c, est)]
            axs[0, j].plot(tt, y, 'k', lw=.7, label='data (ded)'); axs[0, j].plot(tt, yf, 'C3', lw=1, label='fit')
            axs[0, j].set_xlim(-100, 2500); axs[0, j].legend(); axs[0, j].set_title(f'MGAS{c} {est}, T = {T0:.0f} ns')
            axs[0, j].set_xlabel('ns after t0')
            w = np.diff(EDGES)
            axs[1, j].bar(EDGES[:-1], frac / w, width=w, align='edge', color='C0', edgecolor='k')
            axs[1, j].set_xlim(-100, 2500); axs[1, j].set_xlabel('deposition time after t0 (ns)')
            axs[1, j].set_ylabel('fraction per ns')
        plt.tight_layout(); plt.savefig(f'{FIG}/deposition_MGAS{c}.png', dpi=90); plt.close()


if __name__ == '__main__':
    main()
