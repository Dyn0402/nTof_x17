"""boxtest.py <row> -- is the fitted charge of a point on the same scale as that of a muon? The plain sum of the waveform samples of a fixed box is compared with the sum
of the fitted model in the same box, for unclipped, isolated points and for unclipped muons. Equal data/model ratios mean no relative bias from the response model. -> boxtest_<row>.csv"""
from run_muons import *
row = sys.argv[1]; p = pd.read_parquet(f'{OUT}/points_{row}.parquet'); m = pd.read_parquet(f'{OUT}/muons_{row}.parquet'); M = m.Qn.median(); R = []
p = p[(p.kind == 'pair') & ~p.sat & p.Q.between(.2 * M, .8 * M) & (p.asym.abs() < .2) & (p.slf_x < 30) & (p.slf_y < 60) & (p.st2f_x < .4) & (p.st2f_y < .5) & ~p.joint_x & ~p.joint_y & ~p.dead_x & ~p.dead_y & p.u.between(0, 790) & (p.nstr < 60)]
c = fb.config(row)
for t in [file_tag(q) for q in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, c.MX17_FEU_X)][:6]:
    pr = Pair(row, t); a = p[p.file == t[-3:]]; b = m[(m.file == t[-3:]) & ~m.clip_x & ~m.clip_y & ~m.dead_x & ~m.dead_y].head(120).set_index('event_id')
    for ev, D in pr.events(set(a.event_id) | set(b.index)):
        for r in a[a.event_id == ev].to_dict('records'):
            for v in 'xy':
                V = pr.V[v]; i = int(np.abs(V['pos'] - r[f'p_{v}']).argmin()); s = slice(i - 6, i + 7); mo = r[f'q_{v}'] * point_resp(v, V['pos'][s], r[f'p_{v}'], r[f'ta_{v}'], 0., 0., r[f'u_{v}']); w = D[v][0][s]
                for n, T in (('early', 480), ('all', 5000)): k = TS < r[f'ta_{v}'] + T; R.append(('point', v, n, r['u'], w[:, k].sum() / mo[:, k].sum(), r['Q'] / M))
        if ev in b.index:
            r = b.loc[ev]
            for v in 'xy':
                V = pr.V[v]; e = r[f'p0_{v}'] + r[f'w_{v}'] * np.array([0, 1000.]); i, j = np.searchsorted(V['pos'], [e.min() - 5, e.max() + 5]); w = D[v][0][i:j]; mo = wm.model_waveforms(v, V['pos'][i:j], r[f'p0_{v}'], r[f'w_{v}'], r[f't0_{v}'], np.array(r[f'prof_{v}'], float), wm.HYPER)
                for n, T in (('early', 1300), ('all', 5000)): k = TS < r[f't0_{v}'] + T; R.append(('muon', v, n, np.nan, w[:, k].sum() / mo[:, k].sum(), r['Q'] / M))
R = pd.DataFrame(R, columns='what view box u ratio m'.split()); g = R.groupby(['view', 'box', 'what']).ratio.agg(n='size', median='median', s68=lambda x: (x.quantile(.84) - x.quantile(.16)) / 2); g['err'] = 1.25 * g.s68 / np.sqrt(g.n); g.to_csv(f'{OUT}/boxtest_{row}.csv'); print(g.round(4))
