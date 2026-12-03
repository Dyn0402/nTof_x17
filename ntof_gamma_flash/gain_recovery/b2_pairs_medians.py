"""b2_pairs_medians.py -- A-C through-going muons in beam runs: median charge vs time since flash, by pulse type.

Uses $SAG/pairs_beam.parquet and pairs_off.parquet written by b_pairs.py.  q is q_per_len / q_ref of the chamber's
sub-run (q_ref from the P0 late-time median), i.e. normalised to the beam-particle population's late level; the
beam-off column gives raw q_per_len medians of the beam-off cosmic sub-runs for the absolute level.
Windows (ms): 5-10, 10-15, 15-20, 20-30, 30-45, 45-76.  Errors: bootstrap over sub-runs (300).
Writes results/pairs_windows.csv and fig_pairs_windows.png.
    ../../.venv/bin/python b2_pairs_medians.py [--sep 10]
"""
import argparse, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser(); ap.add_argument('--sep', type=float, default=10.0); ap.add_argument('--nboot', type=int, default=300)
a = ap.parse_args()
B = pd.read_parquet(f'{C.SAG}/pairs_beam.parquet'); O = pd.read_parquet(f'{C.SAG}/pairs_off.parquet')
B = B[(B.sep < a.sep) & (B.jdca > 60) & B.tms.notna() & (B.tms >= 1) & (B.tms < 76)]
B = B[((B.e10 > 300) & (B.e10 < 500)) | (B.e10 > 700)].copy(); B['pt'] = (B.e10 > 600).astype(int)
O = O[(O.sep < a.sep) & (O.jdca > 60)]
ref = pd.read_parquet(f'{C.SAG}/pop_norm.parquet', columns=['arm', 'run', 'subrun', 'qref']).drop_duplicates(['arm', 'run', 'subrun'])
W = [(5, 10), (10, 15), (15, 20), (20, 30), (30, 45), (45, 76)]
B['sub'] = B.run + B.subrun
rng = np.random.default_rng(3)
rows = []
for arm in 'AC':
    r = ref[ref.arm == arm]
    s = B.merge(r, on=['run', 'subrun'])
    s = s[s[f'q{arm}'].notna() & (s[f'q{arm}'] < 1e5)].copy(); s['x'] = s[f'q{arm}'] / s.qref
    off = O[f'q{arm}'].dropna(); off = off[off < 1e5].median()
    subs = s['sub'].unique()
    idx = {u: np.where(s['sub'].to_numpy() == u)[0] for u in subs}
    for lo, hi in W:
        m = ((s.tms >= lo) & (s.tms < hi)).to_numpy()
        for nm, sel in (('all', np.ones(len(s), bool)), ('par', (s.pt == 0).to_numpy()), ('ded', (s.pt == 1).to_numpy())):
            mm = m & sel
            med = np.median(s.x.to_numpy()[mm]) if mm.sum() else np.nan
            bs = []
            for _ in range(a.nboot):
                pick = np.concatenate([idx[u] for u in rng.choice(subs, len(subs))])
                k = pick[mm[pick]]
                bs.append(np.median(s.x.to_numpy()[k]) if len(k) else np.nan)
            rows.append(dict(arm=arm, t_lo=lo, t_hi=hi, pt=nm, n=int(mm.sum()), median_x=med, err=np.nanstd(bs), beam_off_median_q=off))
res = pd.DataFrame(rows)
# ratios
out = []
for arm in 'AC':
    for lo, hi in W:
        q = res[(res.arm == arm) & (res.t_lo == lo)].set_index('pt')
        out.append(dict(arm=arm, t_lo=lo, t_hi=hi, ratio_ded_par=q.median_x['ded'] / q.median_x['par'],
                        ratio_err=q.median_x['ded'] / q.median_x['par'] * np.hypot(q.err['ded'] / q.median_x['ded'], q.err['par'] / q.median_x['par'])))
res.to_csv(f'{C.RES}/pairs_windows.csv', index=False); pd.DataFrame(out).to_csv(f'{C.RES}/pairs_windows_ratio.csv', index=False)
print(res.round(3).to_string()); print(pd.DataFrame(out).round(3).to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for i, arm in enumerate('AC'):
    for nm, c in (('par', 'C0'), ('ded', 'C3')):
        q = res[(res.arm == arm) & (res.pt == nm)]
        ax[i].errorbar(np.sqrt(q.t_lo * q.t_hi), q.median_x, q.err, fmt='o-', c=c, label=nm)
    ax[i].set_xscale('log'); ax[i].set_title(f'A-C muons, chamber {arm}'); ax[i].set_xlabel('t since flash [ms]'); ax[i].set_ylabel('median q/q_ref'); ax[i].legend()
fig.tight_layout(); fig.savefig(f'{C.FIG}/fig_pairs_windows.png', dpi=110)
