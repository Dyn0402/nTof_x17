"""s04_bench.py -- bench head-on stacks (chamber A 6-27 drift scan, five fields; chamber E long run 6-24) rebuilt as in
pg_twov.extract (interior, unsaturated, |tan_x| < 0.03, aligned on the leading edge), with a block jackknife."""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DATA = os.environ.get('PAPER1_ATTACH_DATA', os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper1_attach'))
sys.path[:0] = [os.path.join(REPO, 'rerun', 'calib', 's4'), os.path.join(REPO, 'sps_beam_test_26', 'analysis', 'cloud_basics')]
import s4f_fit
import x_width as xw
from rc_diffusion import stack, GRID
B = DATA + '/bench'
K = 'c26__mx17_det3_saturday_scan_6-27-26__drift_scan_resist_490V_drift_%dV__mx17_3|in30'
ROWS = {f'A_{V}V': (f'det3_{V}V_headon.pkl', f'fit_T{T}.json', K % V) for V, T in ((300, 2340), (500, 1560), (700, 1120), (900, 850), (1100, 740))}
ROWS['E_long'] = ('det4_long_headon.pkl', 'fit_T910.json', 'g_det4|in30')
out = {}
for name, (pk, fj, key) in ROWS.items():
    arm = json.load(open(os.path.join(B, 'fit_v2', fj)))[key]
    ev = s4f_fit.load(os.path.join(B, pk))
    nrec = len(next(iter(ev.values()))['x']['W'][0])
    ev = s4f_fit.mask(ev, set(arm['mask_x']))
    (x0, x1), (y0, y1), d, side = arm['edge'][0]['x'], arm['edge'][0]['y'], arm['edge'][1], arm['edge'][2]
    ev = {k: e for k, e in ev.items() if (min(e['ref_mesh_x'] - x0, x1 - e['ref_mesh_x'], e['ref_mesh_y'] - y0, y1 - e['ref_mesh_y']) >= d)}
    ev = {k: e for k, e in ev.items() if e['x']['W'].max() < arm['sat']}
    n, M = stack(ev, 'x', tan_max=xw.TAN)
    y = np.nansum(M, axis=0); sel = np.all(np.isfinite(M), axis=0); y[~sel] = np.nan
    ks = sorted(ev); nb = 20 if n >= 400 else 10
    # jackknife over the events that enter the stack (in key order)
    used = [k for k in ks if abs(ev[k]['tan_x']) <= xw.TAN]
    blocks = np.array_split(np.arange(len(used)), nb)
    jk = []
    for b in blocks:
        drop = set(used[i] for i in b)
        _, Mb = stack({k: e for k, e in ev.items() if k not in drop}, 'x', tan_max=xw.TAN)
        q = np.nansum(Mb, axis=0); q[~np.all(np.isfinite(Mb), axis=0)] = np.nan
        jk.append(q)
    out[name] = dict(n=n, T=arm['T'], y=y, jk=np.array(jk))
    print(name, 'n', n, 'T fit', round(arm['T']), 'record samples', nrec, 'finite grid', GRID[np.isfinite(y)][[0, -1]])
np.savez(DATA + '/bench/bench_stacks.npz', grid=GRID, **{f'{k}_{q}': v[q] for k, v in out.items() for q in ('y', 'jk', 'n', 'T')})
