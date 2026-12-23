#!/usr/bin/env python3
"""gap_methods.py -- the drift gaps of A, C, D at n_TOF by two methods, each calibrated on simulated muons of known gap (gap_closure.py).

duration   g = kappa x kw x v_t x T_true, v_t = GAP / T_box, so g = kappa x kw x GAP x c with c = T_true / T_box from the simulation, with
           the data's own |tan| distribution (replaces the head-on and bench-A box factors of distance/insitu_gaps.py).
width      no time at all: the charge-weighted rms of the strip cluster grows as rms^2 = s^2 + g^2 tan^2 / 12.  The slope of the binned median
           rms^2 against tan^2 is measured on the data and on the simulation at 25 to 31 mm, and read back as a gap.
Both use the true tangent, so both scale with the A-C (B-D) line angles through kappa.  Data: beam-off cosmics, pass's clean single tracks (vt_npz).
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]
sys.path[:0] = [str(REPO), str(REPO / 'rerun/model_audit/followups/fa_gas_v_tilt'), str(REPO / 'rerun/ntof/vt')]
import colsum, vt_table as V  # noqa: E402
W = Path('/media/ucla/work'); SIM = W / 'ntof_pass2/gaps'
GAP = {'A': 28.08, 'C': 28.0, 'D': 29.44}
colsum.T0_GRID, colsum.T_GRID = np.arange(-300., 900.1, 5.), np.arange(300., 1500.1, 5.)
E = np.linspace(0, .5, 11); FIT = (0.1, 0.45)


def data(arm):
    vt = pd.read_parquet(W / 'ntof_pass1/vt/vt_smooth.parquet'); vt = vt[(vt.arm == arm) & (vt.trigger == 'cosmic')]
    K = json.load(open(REPO / 'rerun/ntof/pass2/distance/results/insitu_gaps.json'))['kappa']['new']
    D = {p: [] for p in 'xy'}
    for r in vt.itertuples():
        f = W / f'ntof_pass1/vt_npz/run_{r.run}/{r.subrun}/vt_run_{r.run}_{r.subrun}_{r.tag}_{arm}.npz'
        if not f.exists(): continue
        z = np.load(f)
        if not len(z['eid']): continue
        for p in 'xy':
            ok = ~z[f'{p}_sat'].astype(bool) & (z[f'{p}_nsig'] >= 5) & (z[f'{p}_ncl'] == 1)
            D[p].append(dict(t=np.abs(z[f'{p}_tan_pass'][ok]) * r.v_bundle / (K[arm + p]['kappa'] * r.v_fit), rms=z[f'{p}_rms'][ok], S=z[f'{p}_S'][ok], run=np.full(ok.sum(), r.run)))
    return {p: {k: np.concatenate([d[k] for d in D[p]]) for k in ('t', 'rms', 'S', 'run')} for p in 'xy'}, {p: K[arm + p]['kappa'] for p in 'xy'}


def sim(f):
    z = np.load(f); o = {}
    for p in 'xy':
        ok = ~z[f'{p}_sat'] & (z[f'{p}_nsig'] >= 5) & (z[f'{p}_ncl'] == 1); o[p] = dict(t=np.abs(z[f'{p}_tan'][ok]), rms=z[f'{p}_rms'][ok], S=z[f'{p}_S'][ok])
    return float(z['gap']), float(z['v']), float(z['atten']), o


def slope(t, rms, rng=None):
    if rng is not None: i = rng.integers(0, len(t), len(t)); t, rms = t[i], rms[i]
    k = np.digitize(t, E) - 1; x, y, w = [], [], []
    for b in range(len(E) - 1):
        m = k == b
        if FIT[0] <= E[b] and E[b + 1] <= FIT[1] + .051 and m.sum() >= 20: x.append(np.mean(t[m] ** 2)); y.append(np.median(rms[m] ** 2)); w.append(m.sum() ** .5)
    return np.polyfit(x, y, 1, w=w)[0] if len(x) >= 4 else np.nan


def main():
    rng = np.random.default_rng(3); rows = []; extra = []; prof = {}
    for arm in 'ACD':
        D, kap = data(arm); _, grid, tm = V.bundle_facts(arm); G = colsum.GridFit(colsum.Kern(grid, tm), 20)
        kw = json.load(open(W / f'ntof_pass1/bundles/pf/{arm}_E2_cos/bundle.json')); kw = kw.get('kw') or kw['angle_constants']['kw']
        SS = [sim(f) + (Path(f).stem,) for f in sorted(glob.glob(str(SIM / f'sim_{arm}_*.npz')))]
        for p in 'xy':
            d = D[p]; h = np.histogram(d['t'], E)[0] / len(d['t']); med = lambda S: np.median(S / S.max(1, keepdims=True), 0)
            T_d = G.fit(med(d['S'].astype(float)))[1]; cal = []
            for g, v, at, o, name in SS:
                s = o[p]; k = np.digitize(s['t'], E) - 1; pr = h[np.clip(k, 0, 9)] / np.maximum(np.bincount(np.clip(k, 0, 9), minlength=10), 1)[np.clip(k, 0, 9)] * (k < 10)
                Ts = [G.fit(med(s['S'][rng.choice(len(k), 4000, p=pr / pr.sum())].astype(float)))[1] for _ in range(5)]
                q = dict(arm=arm, view=p, sim=name, gap=g, v=v, atten=at, T_true=g / v * 1e3, T_box=np.mean(Ts), ratio=np.mean(Ts) / (g / v * 1e3), slope=slope(s['t'], s['rms'])); extra.append(q); cal.append(q)
            C = pd.DataFrame(cal); m = (C.atten == 0) & (C.v == C.v.mode()[0]); c = 1 / np.polyval(np.polyfit(C.T_box[m], C.ratio[m], 1), T_d)
            g_T = kap[p] * kw[p] * GAP[arm] * c
            sd = slope(d['t'], d['rms']); se = np.std([slope(d['t'], d['rms'], rng) for _ in range(100)])
            q = np.polyfit(np.sqrt(C.slope[m]), C.gap[m], 1); g_W = np.polyval(q, np.sqrt(sd)); e_W = q[0] * se / 2 / np.sqrt(sd)
            rows.append(dict(arm=arm, view=p, n=len(d['t']), T_pooled=T_d, box_over_true=1 / c, gap_duration=g_T, gap_width=g_W, gap_width_err=e_W, raw_width=np.sqrt(12 * sd)))
            prof[f'{arm}{p}_data'] = med(d['S'].astype(float)); prof[f'{arm}{p}_tan'] = d['t']; prof[f'{arm}{p}_rms'] = d['rms']
    R = pd.DataFrame(rows); X = pd.DataFrame(extra); print(R.round(3).to_string(index=False)); print(X.round(3).to_string(index=False))
    R.to_csv(HERE / 'results/gap_methods.csv', index=False); X.to_csv(HERE / 'results/sim_calibration.csv', index=False)
    np.savez_compressed(SIM / 'profiles.npz', **prof)


if __name__ == '__main__':
    main()
