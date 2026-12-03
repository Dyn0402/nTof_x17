"""b_pairs.py -- through-going muons crossing A and C: a population that does not depend on the beam.

Selection (as ntof_cosmics/inbeam_through_goers.py, on the pass-1 analysis view): exactly one gated track in A and one
in C in the same trigger, the two track lines within SEP mm of each other, and the joined line > 60 mm from the beam
axis (no capsule pairs).  Each chamber's q_per_len is used when finite (null where the drift column rails).
Beam-on: stat090 sub-runs of pop_norm (so the same sub-runs, pulse types and normalisation as a1_main.py).
Beam-off: the pass-1 cosmic sub-runs (`cosbounce_cos`), no flash, so only the charge level is compared.

Outputs: $SAG/pairs_beam.parquet, $SAG/pairs_off.parquet, results/pairs_q_vs_t.csv, results/pairs_levels.csv,
fig_pairs.png.
    ../../.venv/bin/python b_pairs.py [--sep 10] [--nboot 300]
"""
import argparse, glob, re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import common as C, sagfit as S
warnings.filterwarnings('ignore')
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from ntof_cosmics.cosmic_tracks import _axis_dca  # noqa: E402
from sept26_prelim_analysis.source_imaging import _dca_two_lines  # noqa: E402

COLS = ['run', 'subrun', 'event_id', 'arm', 'gated', 'p0_x', 'p0_y', 'p0_z', 'd_x', 'd_y', 'd_z', 'q_per_len',
        't_since_flash_ns', 'x_n_strips', 'y_n_strips']
ap = argparse.ArgumentParser(); ap.add_argument('--sep', type=float, default=10.0); ap.add_argument('--nboot', type=int, default=300)
ap.add_argument('--rebuild', action='store_true')
a = ap.parse_args()
TR = f'{C.WORK}/ntof_pass1/stage3_vt'


def pairs_of(t):
    t = t[t.gated.astype(bool) & t.arm.isin(['A', 'C'])]
    k = ['run', 'subrun', 'event_id']
    n = t.groupby(k + ['arm']).size().unstack(fill_value=0)
    if 'A' not in n or 'C' not in n:
        return None
    ok = n[(n.A == 1) & (n.C == 1)].index
    t = t.set_index(k); t = t[t.index.isin(ok)].reset_index()
    A = t[t.arm == 'A'].sort_values(k).reset_index(drop=True); B = t[t.arm == 'C'].sort_values(k).reset_index(drop=True)
    if len(A) == 0: return None
    P1, D1 = A[['p0_x', 'p0_y', 'p0_z']].to_numpy(float), A[['d_x', 'd_y', 'd_z']].to_numpy(float)
    P2, D2 = B[['p0_x', 'p0_y', 'p0_z']].to_numpy(float), B[['d_x', 'd_y', 'd_z']].to_numpy(float)
    _V, sep = _dca_two_lines(P1, D1, P2, D2)
    J = P2 - P1; J /= np.linalg.norm(J, axis=1)[:, None]
    o = A[k].copy()
    o['qA'] = A.q_per_len.to_numpy(); o['qC'] = B.q_per_len.to_numpy(); o['sep'] = sep
    o['jdca'] = _axis_dca(P1, J)[0]; o['tms'] = A.t_since_flash_ns.to_numpy() / 1e6
    o['nsA'] = (A.x_n_strips + A.y_n_strips).to_numpy(); o['nsC'] = (B.x_n_strips + B.y_n_strips).to_numpy()
    return o


def build(pattern, subs=None):
    parts = []
    for p in sorted(glob.glob(pattern)):
        m = re.search(r'tracks_(run_\d+)_(\S+?)\.parquet', p)
        if subs is not None and (m.group(1), m.group(2)) not in subs:
            continue
        o = pairs_of(pd.read_parquet(p, columns=COLS))
        if o is not None: parts.append(o)
    return pd.concat(parts, ignore_index=True)


if a.rebuild or not Path(f'{C.SAG}/pairs_beam.parquet').exists():
    pop = pd.read_parquet(f'{C.SAG}/pop_norm.parquet', columns=['run', 'subrun'])
    subs = set(map(tuple, pop.drop_duplicates().to_numpy()))
    B = build(f'{TR}/tracks_run_*_stat090_*.parquet', subs)
    inten = pd.concat([pd.read_parquet(f).assign(run=re.search(r'intensity_(run_\d+)_', f).group(1),
                       subrun=re.search(r'_(stat090_\d+)\.', f).group(1))[['run', 'subrun', 'eventId', 'intensity_e10']]
                       for f in glob.glob(f'{C.SAG}/intensity/intensity_*.parquet')]).rename(columns={'eventId': 'event_id', 'intensity_e10': 'e10'})
    B = B.merge(inten.drop_duplicates(['run', 'subrun', 'event_id']), on=['run', 'subrun', 'event_id'], how='left')
    B.to_parquet(f'{C.SAG}/pairs_beam.parquet')
    O = build(f'{TR}/tracks_run_*_cosbounce_cos_*.parquet')
    O.to_parquet(f'{C.SAG}/pairs_off.parquet')
B = pd.read_parquet(f'{C.SAG}/pairs_beam.parquet'); O = pd.read_parquet(f'{C.SAG}/pairs_off.parquet')
sel = lambda d: (d.sep < a.sep) & (d.jdca > 60)
B = B[sel(B) & B.tms.notna() & (B.tms >= 1) & (B.tms < 76)]; O = O[sel(O)]
B = B[((B.e10 > 300) & (B.e10 < 500)) | (B.e10 > 700)].copy(); B['pt'] = (B.e10 > 600).astype(int)
print('beam pairs', len(B), 'ded', B.pt.sum(), '; beam-off pairs', len(O))

# normalisation: the same q_ref as a1_main (per chamber, sub-run, late time) from pop_norm
ref = pd.read_parquet(f'{C.SAG}/pop_norm.parquet', columns=['arm', 'run', 'subrun', 'qref', 'sidx']).drop_duplicates(['arm', 'run', 'subrun'])
rows, cubes = [], {}
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
B['tb'] = np.clip(np.searchsorted(C.T_EDGES, B.tms, side='right') - 1, 0, 14)
for arm in 'AC':
    r = ref[ref.arm == arm]
    s = B.merge(r[['run', 'subrun', 'qref', 'sidx']], on=['run', 'subrun'], how='inner')
    s = s[s[f'q{arm}'].notna() & (s[f'q{arm}'] < 1e5) & (s[f'q{arm}'] > 0)]
    s['lx'] = np.log10(s[f'q{arm}'] / s.qref)
    cube = S.hist_cube(s)
    lg, err, boots, nab = S.gains_with_boot(cube, nboot=a.nboot)
    for t in range(15):
        for p in (0, 1):
            m = s[(s.tb == t) & (s.pt == p)]
            rows.append(dict(arm=arm, t_mid=C.T_MID[t], pt='ded' if p else 'par', n=len(m), median_x=(10 ** m.lx).median(),
                             g=10 ** lg[t, p], g_err=10 ** lg[t, p] * np.log(10) * err[t, p],
                             median_nstrips=m[f'ns{arm}'].median()))
    R = 10 ** (boots[:, :, 1] - boots[:, :, 0]); R0 = 10 ** (lg[:, 1] - lg[:, 0]); Re = np.nanstd(R, axis=0)
    for t in range(15):
        for j in (0, 1):
            rows[-30 + 2 * t + j]['R_ded_over_par'] = R0[t]; rows[-30 + 2 * t + j]['R_err'] = Re[t]
    i = 0 if arm == 'A' else 1
    ax[i].errorbar(C.T_MID, R0, Re, fmt='ko'); ax[i].axhline(1, c='gray', lw=.5); ax[i].set_xscale('log'); ax[i].set_ylim(0.8, 1.2)
    ax[i].set_title(f'A-C muons, chamber {arm}: gain ded/par'); ax[i].set_xlabel('t since flash [ms]')
tab = pd.DataFrame(rows); tab.to_csv(f'{C.RES}/pairs_q_vs_t.csv', index=False)
# time dependence of the muon charge itself (all pulses): population is beam independent
for arm in 'AC':
    t_ = tab[tab.arm == arm].groupby('t_mid').apply(lambda g: np.average(g.median_x, weights=g.n))
    ax[2].plot(t_.index, t_.values, 'o-', label=f'chamber {arm} (median q/q_ref)')
ax[2].set_xscale('log'); ax[2].legend(); ax[2].set_xlabel('t since flash [ms]'); ax[2].set_title('muon charge vs t (all pulses)')
fig.tight_layout(); fig.savefig(f'{C.FIG}/fig_pairs.png', dpi=110)

# absolute level: beam-on late muons vs beam-off cosmics, raw q_per_len medians
lv = []
for arm in 'AC':
    q = f'q{arm}'
    off = O[q].dropna(); off = off[off < 1e5]
    for nm, m in (('par', (B.pt == 0)), ('ded', (B.pt == 1))):
        for lo, hi in ((1, 10), (10, 20), (20, 40), (40, 76)):
            b = B[m & (B.tms >= lo) & (B.tms < hi)][q].dropna(); b = b[b < 1e5]
            lv.append(dict(arm=arm, pt=nm, t_lo=lo, t_hi=hi, n=len(b), median_q=b.median(), beam_off_median_q=off.median(),
                           n_off=len(off), ratio_to_beam_off=b.median() / off.median()))
pd.DataFrame(lv).to_csv(f'{C.RES}/pairs_levels.csv', index=False)
print(pd.DataFrame(lv).round(3).to_string())
print(tab[tab.pt == 'ded'][['arm', 't_mid', 'n', 'median_x', 'g', 'R_ded_over_par', 'R_err']].round(3).to_string())
