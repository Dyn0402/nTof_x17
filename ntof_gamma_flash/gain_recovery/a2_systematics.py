"""a2_systematics.py -- position bands, selection variants, run periods and the previous-pulse test for R(t).

R(t) = gain(dedicated)/gain(parasitic) from the truncated-template fit of sagfit.py, at the same time since flash.
Variants (all with sub-run bootstrap, --nboot):
  pos_y / pos_x   three bands in y_local / x_local (edges -70, 70 mm), q_ref per band (so a band's own gain level drops out)
  cut_*           truncation x > 0.7 / 1.0 / 1.3 (low-charge leakage and additive-offset test: a multiplicative gain
                  change gives the same R for every cut)
  tan_lt035       |tanx|,|tany| < 0.35 (angle range fixed)
  single          event_class NONE or SINGLE (no other tracks in the trigger)
  period_*        run groups 79-98, 100-124, 128-147, 150-162
  prev_*          late-time (40-76 ms) gain by current and previous pulse type
Outputs results/systematics_R.csv (arm, variant, t_mid, R, R_err, n) and results/prev_pulse.csv, fig_systematics.png.
    ../../.venv/bin/python a2_systematics.py [--nboot 100]
"""
import argparse, glob, re, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C, sagfit as S
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser(); ap.add_argument('--nboot', type=int, default=100); a = ap.parse_args()
d = pd.read_parquet(f'{C.SAG}/pop_norm.parquet')
d['rn'] = d.run.str.extract(r'(\d+)')[0].astype(int)
rows = []

def R_of(s, lxcol, variant, arm, lxcut=None):
    if len(s) == 0: return
    cube = S.hist_cube(s, lxcol)
    lg, err, boots, nab = S.gains_with_boot(cube, nboot=a.nboot, lxcut=lxcut)
    R = 10 ** (boots[:, :, 1] - boots[:, :, 0]); R0 = 10 ** (lg[:, 1] - lg[:, 0]); Re = np.nanstd(R, axis=0)
    for t in range(15):
        rows.append(dict(arm=arm, variant=variant, t_mid=C.T_MID[t], R=R0[t], R_err=Re[t], n_ded=int(nab[t, 1]), n_par=int(nab[t, 0]),
                         g_ded=10 ** lg[t, 1], g_par=10 ** lg[t, 0]))

for arm in ['A', 'C']:
    s = d[d.arm == arm]
    for b in range(3):
        R_of(s[s.yb == b], 'lxy', f'pos_y{b}', arm)
        R_of(s[s.xb == b], 'lxx', f'pos_x{b}', arm)
    for cut in (0.7, 1.0, 1.3):
        R_of(s, 'lx', f'cut_{cut}', arm, lxcut=np.log10(cut))
    R_of(s[(s.tanx.abs() < 0.35) & (s.tany.abs() < 0.35)], 'lx', 'tan_lt035', arm)
    R_of(s[s.event_class.isin(['NONE', 'SINGLE'])], 'lx', 'single', arm)
    for lo, hi in ((79, 98), (100, 124), (128, 147), (150, 162)):
        R_of(s[(s.rn >= lo) & (s.rn <= hi)], 'lx', f'period_{lo}-{hi}', arm)
res = pd.DataFrame(rows); res.to_csv(f'{C.RES}/systematics_R.csv', index=False)

# previous pulse: (ntof_run, bunch) -> e10 over all sub-runs
inten = pd.concat([pd.read_parquet(f, columns=['ntof_run', 'bunch', 'intensity_e10']) for f in glob.glob(f'{C.SAG}/intensity/*.parquet')])
inten = inten.drop_duplicates(['ntof_run', 'bunch']).set_index(['ntof_run', 'bunch']).intensity_e10
def cls(e): return np.where(np.isnan(e), 'missing', np.where(e > 700, 'ded', np.where((e > 300) & (e < 500), 'par', 'other')))
prow = []
for arm in ['A', 'C']:
    s = d[(d.arm == arm) & (d.tms >= 40)].copy()
    key = list(zip(s.ntof_run.astype(int), s.bunch.astype(int) - 1))
    s['prev'] = cls(inten.reindex(key).to_numpy())
    key2 = list(zip(s.ntof_run.astype(int), s.bunch.astype(int) - 2))
    s['prev2'] = cls(inten.reindex(key2).to_numpy())
    for (pt, pv), g in s.groupby(['pt', 'prev']):
        if len(g) < 3000: continue
        cube = S.hist_cube(g)
        c = cube.sum(0).sum(0)[1 if pt else 0]   # all tb are >=40 ms here
        # gain relative to the all-late template of the same arm
        T = S.template(S.hist_cube(s).sum(axis=(0, 1, 2)))
        lg = S.fit_gain(c, T)
        W = S.boot_weights(cube.shape[0], a.nboot)
        bs = [S.fit_gain(np.tensordot(w, cube, axes=(0, 0)).sum(0)[1 if pt else 0], T) for w in W]
        prow.append(dict(arm=arm, cur='ded' if pt else 'par', prev=pv, n=len(g), g=10 ** lg, g_err=10 ** lg * np.log(10) * np.nanstd(bs),
                         median_x=(10 ** g.lx).median()))
pd.DataFrame(prow).to_csv(f'{C.RES}/prev_pulse.csv', index=False)
print(pd.DataFrame(prow).round(4).to_string())

fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for i, arm in enumerate(['A', 'C']):
    r = res[res.arm == arm]
    for v, col in (('pos_y0', 'C0'), ('pos_y1', 'C1'), ('pos_y2', 'C2')):
        q = r[r.variant == v]; ax[i, 0].errorbar(q.t_mid * (1 + 0.03 * int(v[-1])), q.R, q.R_err, fmt='o-', c=col, label=v, ms=3)
    for v, col in (('pos_x0', 'C0'), ('pos_x1', 'C1'), ('pos_x2', 'C2')):
        q = r[r.variant == v]; ax[i, 1].errorbar(q.t_mid * (1 + 0.03 * int(v[-1])), q.R, q.R_err, fmt='o-', c=col, label=v, ms=3)
    for j, v in enumerate(['cut_0.7', 'cut_1.0', 'cut_1.3', 'tan_lt035', 'single']):
        q = r[r.variant == v]; ax[i, 2].errorbar(q.t_mid * (1 + 0.02 * j), q.R, q.R_err, fmt='o-', ms=3, label=v)
    for j in range(3):
        ax[i, j].set_xscale('log'); ax[i, j].set_ylim(0.88, 1.06); ax[i, j].axhline(1, c='gray', lw=.5); ax[i, j].set_xlim(6, 90)
        ax[i, j].legend(fontsize=6); ax[i, j].set_title(f'chamber {arm}'); ax[i, j].set_ylabel('R = ded/par gain')
fig.tight_layout(); fig.savefig(f'{C.FIG}/fig_systematics.png', dpi=110)
