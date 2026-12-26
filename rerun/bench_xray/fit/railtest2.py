"""railtest2.py <mode,mode> <row ...> -- clipping test with recorded waveforms only: an unclipped recorded point is cut at an artificial rail at a fraction r of its own peak sample and fitted again;
ratio to the charge without the rail. No simulated pulse enters. A point whose peak is A at true gain and is cut at r A behaves like a charge 1/r times larger at the real rail. -> railtest2.parquet. Every treatment of ptlib.treat; the recorded pulses have no overdrive recovery, so this measures only what each treatment loses by using fewer samples."""
from run_points import *
import ptlib
def jobr(a):
    row, t, modes = a; p = pd.read_parquet(f'{OUT}/points_{row}.parquet'); p = p[(p.file == t[-3:]) & (p.kind == 'pair') & ~p.sat & p.Q.between(4000, 20000) & (p.asym.abs() < .2) & (p.slf_x < 40) & (p.slf_y < 60) & (p.st2f_x < .5) & (p.st2f_y < .6) & ~p.joint_x & ~p.joint_y & ~p.dead_x & ~p.dead_y & (p.nstr < 60) & p.u.between(-20, 850)]
    if not len(p): return pd.DataFrame()
    pr = Pair(row, t); out = []
    for ev, D in pr.events(p.event_id.unique()):
        for r in p[p.event_id == ev].to_dict('records'):
            PW = {}
            for v in 'xy': V = pr.V[v]; W, raw, ft = D[v]; i = int(np.abs(V['pos'] - r[f'p_{v}']).argmin()); PW[v] = window(W, raw, V['noise'], V['pos'], V['ch'], i - 7, i + 8, V['dead'])
            A = {v: PW[v]['W'].max() for v in 'xy'}; A0 = max(A.values()); p0, ta, t0 = ([r[f'{k}_{v}'] for v in 'xy'] for k in ('p', 'ta', 't0'))
            for mode in modes:
                ptlib.TJ = 10. if 'j' in mode else 0.
                for f in (1., .8, .65, .5, .4, .3, .2):          # one rail for both views, at f x the larger peak
                    Q = [treat(dict(PW[v], W=np.minimum(PW[v]['W'], f * A0), clip=PW[v]['W'] >= f * A0) if f < 1 else dict(PW[v], clip=np.zeros(PW[v]['W'].shape, bool)), mode.split('+')[0]) for v in 'xy']
                    b = fit_pair(*Q, p0, ta, t0, hard='T' in mode) if '+' in mode else [fit_point(v, q, x, y, z, None, False) for v, q, x, y, z in zip('xy', Q, p0, ta, t0)]
                    for v, z in zip('xy', b): out.append((mode, row, ev, v, f, r['u'], z['q'], z['q'], z['nclip'], z['fclip'], A[v]))
    return pd.DataFrame(out, columns='mode row event_id view rail u q qf nclip fclip peak'.split())
if __name__ == '__main__':
    J = []
    for row in sys.argv[2:]: c = fb.config(row); J += [(row, file_tag(q), sys.argv[1].split(',')) for q in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, c.MX17_FEU_X)]
    with ProcessPoolExecutor(5) as ex: d = pd.concat(ex.map(jobr, J), ignore_index=True)
    K = ['mode', 'row', 'event_id', 'view', 'u']; r0 = d[d.rail == 1].drop_duplicates(K).set_index(K); d = d.join(r0[['q', 'qf']].add_suffix('0'), on=K); d['R'] = d.q / d.q0; d['Rf'] = d.qf / d.qf0; d.to_parquet(f'{OUT}/railtest2.parquet'); S = lambda x: (x.quantile(.84) - x.quantile(.16)) / 2
    print(d.groupby(['mode', 'view', 'rail']).agg(n=('R', 'size'), R=('R', 'median'), s=('R', S), fclip=('fclip', 'median')).unstack('rail')[['R', 's']].round(2).to_string())
    e = d.pivot_table(index=['mode', 'row', 'event_id', 'u', 'rail'], columns='view', values='q').reset_index(); e['Q'] = e.x + e.y; e = e.join(e[e.rail == 1].drop_duplicates(['mode', 'row', 'event_id', 'u']).set_index(['mode', 'row', 'event_id', 'u'])['Q'].rename('Q0'), on=['mode', 'row', 'event_id', 'u']); e['R'] = e.Q / e.Q0; print('sum of views'); print(e.groupby(['mode', 'rail']).agg(R=('R', 'median'), s=('R', S)).unstack('rail').round(2).to_string())
