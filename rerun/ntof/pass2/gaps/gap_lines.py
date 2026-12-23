#!/usr/bin/env python3
"""gap_lines.py -- the n_TOF drift gaps of A, C, D from cosmic muons that cross two opposite chambers (A-C, B-D).

The true tangent j of each track comes from the two positions and the chamber distance (239.6 / 239.1 mm).  On exactly these tracks:
  duration  g = v_ang x T_true.  v_ang = kw x (slope of tan_pass v_b / v_t on j) x v_t; T_true = box fit of the median drift column / the
            box-over-true ratio of simulated muons.
  width     rms^2 of the strip cluster against j^2 (slope g^2 / 12 plus threshold losses), read back through the same slope on simulated
            muons.  No time and no velocity.
Simulation: gap_closure.py at gaps 23 to 31 mm with 1.4 x the nominal charge, which matches the cosmics (results/match in the report).
Both methods share j, so a wrong chamber distance moves both by 1 % per 2.4 mm.  Errors: bootstrap over tracks.
"""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[3]
sys.path[:0] = [str(REPO), str(HERE), str(REPO / 'rerun/model_audit/followups/fa_gas_v_tilt'), str(REPO / 'rerun/ntof/vt')]
import colsum, vt_table as V, gap_methods as M  # noqa: E402
W, SIM, E = M.W, M.SIM, np.linspace(0, .5, 11)
K = ['run', 'subrun', 'tag', 'event_id']


def load(arm):
    L = pd.read_parquet(W / f'ntof_pass2/d239/lines/{"bd_" if arm == "D" else ""}lines.parquet')
    L = L.rename(columns={'jz': 'j_x'} if arm == 'D' else {'jx': 'j_x'}).rename(columns={'jy': 'j_y'})
    L['run'] = L.run.astype(str).str.replace('run_', '').astype(int)
    if arm == 'D': L['u'], L['v'] = L.x_local_d, L.y_local_d
    else: L['u'], L['v'] = L[f'x_local_{arm.lower()}'], L[f'y_local_{arm.lower()}']
    vt = pd.read_parquet(W / 'ntof_pass1/vt/vt_smooth.parquet'); vt = vt[vt.arm == arm].set_index(['run', 'subrun', 'tag'])
    out = {p: [] for p in 'xy'}
    for (r, s, t), g in L.groupby(['run', 'subrun', 'tag']):
        f = W / f'ntof_pass1/vt_npz/run_{r}/{s}/vt_run_{r}_{s}_{t}_{arm}.npz'
        if not f.exists() or (r, s, t) not in vt.index: continue
        z = np.load(f); vr = vt.loc[(r, s, t)]; g = g.drop_duplicates('event_id').set_index('event_id')
        e = z['eid']; hit = np.isin(e, g.index)
        if not hit.any(): continue
        G = g.loc[e[hit]]
        for p in 'xy':
            q = {k: z[f'{p}_{k}'][hit] for k in ('nsig', 'ncl', 'rms', 'sat', 'tan_pass', 'S')}
            ok = ~q['sat'].astype(bool) & (q['nsig'] >= 5) & (q['ncl'] == 1)
            out[p].append(dict(j=G[f'j_{p}'].to_numpy()[ok], w=q['tan_pass'][ok] * vr.v_bundle / vr.v_fit, rms=q['rms'][ok], S=q['S'][ok].astype(float), vt=np.full(ok.sum(), vr.v_fit),
                               u=G.u.to_numpy()[ok], v=G.v.to_numpy()[ok], run=np.full(ok.sum(), r)))
    return {p: {k: np.concatenate([d[k] for d in out[p]]) for k in out[p][0]} for p in 'xy'}


def kappa(j, w):
    s = np.sign(np.sum(j * w)); m = np.abs(j) < .5
    for _ in range(4):
        a = np.polyfit(j[m], s * w[m], 1); r = s * w - np.polyval(a, j); m = (np.abs(j) < .5) & (np.abs(r) < 3 * 1.4826 * np.median(np.abs(r[m])))
    return a[0]


med = lambda S: np.median(S / S.max(1, keepdims=True), 0)


class Cal:
    def __init__(s, arm):
        _, grid, tm = V.bundle_facts(arm); s.G_kern = colsum.Kern(grid, tm); s.G = colsum.GridFit(s.G_kern, 20); s.Gd = {20: s.G}
        s.sims = [M.sim(f) for f in sorted(glob.glob(str(SIM / f'q14/sim_{arm}_g*.npz')))]; s.T = s._T

    def _T(s, S):
        n = S.shape[1]                        # samples per record: 20 at n_TOF and in the simulation, 32 on the bench
        if n not in s.Gd: s.Gd[n] = colsum.GridFit(s.G_kern, n)
        return s.Gd[n].fit(med(S))[1]

    def curves(s, p, j, rng):
        h = np.histogram(np.abs(j), E)[0] / len(j); T, r, g, sl = [], [], [], []
        for gap, v, _, o in s.sims:
            q = o[p]; k = np.digitize(q['t'], E) - 1; ok = k < 10; n = np.bincount(k[ok], minlength=10); pr = np.where(ok, h[np.clip(k, 0, 9)] / np.maximum(n[np.clip(k, 0, 9)], 1), 0)
            t = np.mean([s.T(q['S'][rng.choice(len(k), 3000, p=pr / pr.sum())].astype(float)) for _ in range(4)]); T.append(t); r.append(t / (gap / v * 1e3)); g.append(gap); sl.append(M.slope(q['t'], q['rms']))
        g = np.array(g); return dict(ratio=np.polyfit(T, r, 1), width=np.polyfit(np.sqrt(sl), g, 1), sim=list(zip(g, T, r, sl)),
                                     width_rms=float(np.std(np.polyval(np.polyfit(np.sqrt(sl), g, 1), np.sqrt(sl)) - g)), T_rms=float(np.std(np.polyval(np.polyfit(T, r, 1), T) - r)))


def gaps(d, c, C, kw):
    T = c.T(d['S']); k = kappa(d['j'], d['w']); sl = M.slope(np.abs(d['j']), d['rms'])
    return dict(T_box=T, kappa=k, dur=k * kw / np.mean(1 / d['vt']) * T / 1e3 / np.polyval(C['ratio'], T), width=np.polyval(C['width'], np.sqrt(sl)), v_ang=k * kw / np.mean(1 / d['vt']))


def main():
    rng = np.random.default_rng(5); rows, reg, save = [], [], {}
    for arm in 'ACD':
        D, c = load(arm), Cal(arm); b = json.load(open(W / f'ntof_pass1/bundles/pf/{arm}_E2_cos/bundle.json')); kw = b.get('kw') or b['angle_constants']['kw']
        for p in 'xy':
            d = D[p]; C = c.curves(p, d['j'], rng); g = gaps(d, c, C, kw[p]); n = len(d['j'])
            B = pd.DataFrame([gaps({k: v[i] for k, v in d.items()}, c, C, kw[p]) for i in (rng.integers(0, n, n) for _ in range(40))]).std()
            rows.append(dict(arm=arm, view=p, n=n, **g, dur_err=np.hypot(B.dur, g['dur'] * C['T_rms']), width_err=np.hypot(B.width, C['width_rms'])))
            save.update({f'{arm}{p}_{k}': d[k] for k in ('j', 'rms', 'w', 'u', 'v')}); save[f'{arm}{p}_col'] = med(d['S'])
            for q, lab in (('u', 'x position'), ('v', 'y position'), ('run', 'time')):
                e = np.quantile(d[q], [0, 1 / 3, 2 / 3, 1]); e[-1] += 1
                for i in range(3):
                    m = (d[q] >= e[i]) & (d[q] < e[i + 1])
                    if m.sum() > 300: x = {k: v[m] for k, v in d.items()}; reg.append(dict(arm=arm, view=p, split=lab, part=i, at=np.median(d[q][m]), n=int(m.sum()), **gaps(x, c, C, kw[p])))
    R, G = pd.DataFrame(rows), pd.DataFrame(reg); print(R.round(3).to_string(index=False)); print(G.round(2).to_string(index=False))
    R.to_csv(HERE / 'results/gap_lines.csv', index=False); G.to_csv(HERE / 'results/gap_lines_split.csv', index=False); np.savez_compressed(SIM / 'lines_profiles.npz', **save)


if __name__ == '__main__':
    main()
