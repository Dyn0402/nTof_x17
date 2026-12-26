"""refit.py <row> <mode[,mode]> [loose] -- pair candidates of points_<row> fitted again with other treatments of clipped strips (ptlib.treat; after '+': j = 10 ns timing error per sample, T = one rigid time; '+' = both views fitted together with one arrival time, ptlib.fit_pair) -> refit_<row>_<mode>.parquet; loose: all pairs, else those near the point cuts"""
from run_points import *
import ptlib
def jobf(a):
    row, t, modes, loose, lo, hi = a; p = pd.read_parquet(f'{OUT}/points_{row}.parquet'); p = p[(p.file == t[-3:]) & (p.kind == 'pair') & (p.nstr < 90)]
    if not loose: p = p[(p.st2f_x < 2) & (p.st2f_y < 2) & (p.slf_x < 120) & (p.slf_y < 120) & (p.asym.abs() < .6) & (p.u_x - p.u_y).abs().lt(120)]
    ids = np.sort(p.event_id.unique())[lo:hi]; p = p[p.event_id.isin(ids)]
    if not len(p): return pd.DataFrame()
    pr = Pair(row, t); out = []
    for ev, D in pr.events(ids):
        for r in p[p.event_id == ev].to_dict('records'):
            for mode in modes:
                o = dict(row=row, file=t[-3:], event_id=ev, ta_x0=r['ta_x'], mode=mode); good = True
                PW, MU = {}, {}; ptlib.TJ = 10. if 'j' in mode else 0.
                for v in 'xy':
                    V = pr.V[v]; W, raw, ft = D[v]; i = int(np.abs(V['pos'] - r[f'p_{v}']).argmin()); a, b = i - 7, i + 8; mm = None
                    if r[f'joint_{v}']: mm = (r[f'mu_p0_{v}'], r[f'mu_w_{v}'], r[f'mu_t0_{v}']); e = mm[0] + mm[1] * np.array([0, 900.]); j, k = np.searchsorted(V['pos'], [e.min() - 3, e.max() + 3]); a, b = min(a, j), max(b, k)
                    PW[v] = treat(window(W, raw, V['noise'], V['pos'], V['ch'], a, b, V['dead']), mode.split('+')[0]); MU[v] = mm
                try:
                    f = [fit_point(v, PW[v], r[f'p_{v}'], r[f'ta_{v}'], r[f't0_{v}'], MU[v], True) for v in 'xy']
                    if '+' in mode: g = fit_pair(PW['x'], PW['y'], [z['p'] for z in f], [r['ta_x'], r['ta_y']], [r['t0_x'], r['t0_y']], (MU['x'], MU['y']), 'T' in mode)
                    else: g = [fit_point(v, PW[v], z['p'], z['ta'], r[f't0_{v}'], MU[v], False) for v, z in zip('xy', f)]
                except Exception: continue
                for v, z, y in zip('xy', f, g):
                    for k in ('q', 'p', 'ta', 'sl', 'st2', 'chi2', 'chi2n'): o[f'{k}f_{v}'] = z[k]
                    for k in ('q', 'p', 'ta', 'chi2', 'chi2n', 'nclip', 'nclipstrip', 'fclip', 'wing'): o[f'{k}_{v}'] = y.get(k, np.nan)
                    o[f'u_{v}'] = y['ta'] - r[f't0_{v}']
                if good: o['id'] = r['p_x']; out.append(o)
    return pd.DataFrame(out)
if __name__ == '__main__':
    row = sys.argv[1]; modes = sys.argv[2].split(','); loose = len(sys.argv) > 3; c = fb.config(row); T = [file_tag(q) for q in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, c.MX17_FEU_X)]
    J = [(row, t, modes, loose, i, i + (60 if loose else 30)) for t in T for i in range(0, 1500 if loose else 150, 60 if loose else 30)]
    with ProcessPoolExecutor(5) as ex: d = pd.concat(ex.map(jobf, J), ignore_index=True)
    for m, g in d.groupby('mode'): g.to_parquet(f'{OUT}/refit_{row}_{m}.parquet'); print(row, m, len(g))
