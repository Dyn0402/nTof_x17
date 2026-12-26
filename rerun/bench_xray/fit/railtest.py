"""railtest.py <row ...> -- clipping test with recorded waveforms only: an unclipped recorded point is cut at an artificial rail at a fraction r of its own peak sample and fitted again;
ratio to the charge without the rail. No simulated pulse enters. A point whose peak is A at true gain and is cut at r A behaves like a charge 1/r times larger at the real rail. -> railtest.parquet"""
from run_points import *
def jobr(a):
    row, t = a; p = pd.read_parquet(f'{OUT}/points_{row}.parquet'); p = p[(p.file == t[-3:]) & (p.kind == 'pair') & ~p.sat & p.Q.between(4000, 20000) & (p.asym.abs() < .2) & (p.slf_x < 40) & (p.slf_y < 60) & (p.st2f_x < .5) & (p.st2f_y < .6) & ~p.joint_x & ~p.joint_y & ~p.dead_x & ~p.dead_y & (p.nstr < 60) & p.u.between(-20, 850)]
    if not len(p): return pd.DataFrame()
    pr = Pair(row, t); out = []
    for ev, D in pr.events(p.event_id.unique()):
        for r in p[p.event_id == ev].to_dict('records'):
            for v in 'xy':
                V = pr.V[v]; W, raw, ft = D[v]; i = int(np.abs(V['pos'] - r[f'p_{v}']).argmin()); P = window(W, raw, V['noise'], V['pos'], V['ch'], i - 7, i + 8, V['dead']); A = P['W'].max()
                for f in (1., .8, .65, .5, .4, .3, .2):
                    Q = dict(P, W=np.minimum(P['W'], f * A) if f < 1 else P['W'], clip=P['W'] >= f * A if f < 1 else np.zeros(P['W'].shape, bool)); b = fit_point(v, Q, r[f'p_{v}'], r[f'ta_{v}'], r[f't0_{v}'], None, False); c = fit_point(v, Q, r[f'p_{v}'], r[f'ta_{v}'], r[f't0_{v}'], None, True); out.append((row, ev, v, f, r['u'], b['q'], c['q'], b['nclip'], b['fclip'], A))
    return pd.DataFrame(out, columns='row event_id view rail u q qf nclip fclip peak'.split())
if __name__ == '__main__':
    J = []
    for row in sys.argv[1:]: c = fb.config(row); J += [(row, file_tag(q)) for q in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, c.MX17_FEU_X)]
    with ProcessPoolExecutor(5) as ex: d = pd.concat(ex.map(jobr, J), ignore_index=True)
    K = ['row', 'event_id', 'view', 'u']; r0 = d[d.rail == 1].drop_duplicates(K).set_index(K); d = d.join(r0[['q', 'qf']].add_suffix('0'), on=K); d['R'] = d.q / d.q0; d['Rf'] = d.qf / d.qf0; d.to_parquet(f'{OUT}/railtest.parquet'); S = lambda x: (x.quantile(.84) - x.quantile(.16)) / 2
    print(d.groupby(['view', 'rail']).agg(n=('R', 'size'), R=('R', 'median'), s=('R', S), lo=('R', lambda x: x.quantile(.05)), hi=('R', lambda x: x.quantile(.95)), Rf=('Rf', 'median'), sf=('Rf', S), fclip=('fclip', 'median')).round(3).to_string())
