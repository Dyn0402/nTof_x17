"""run_muons.py <row> [nproc] [nmax] -- charge of single muons with the estimator of the points (muon_q: same response, errors, rails) at the pass-1 geometry
-> muons_<row>.parquet: event_id, ts, p0/w/t0/tan per view, q_x, q_y, Q, path = sqrt(1 + tan_x^2 + tan_y^2), Qn = Q / path (charge per crossing of the gap at normal incidence), clip flags"""
from run_points import *

MODE = os.environ.get('CLIP', 'prod')          # CLIP=drop: the treatment of points2 -> muons2_<row>.parquet

def jobm(a):
    row, tag, lo, hi = a; k = pd.read_parquet(f'{OUT}/bundles/{row}_events.candidates.parquet'); k = k[(k.acq_tag == tag) & (k['rank'] == 0) & k.track_gated]
    k = k[k.groupby(['event_id', 'plane']).p0.transform('size') == 1]; n = pd.read_parquet(cfile(row), columns=['event_id', 'file', 'nstr']); n = n[n.file == tag[-3:]].groupby('event_id').nstr.max(); k = k[k.event_id.map(n).fillna(999) < 60]
    x = k[k.plane == 'x'].merge(k[k.plane == 'y'], on='event_id', suffixes=('_x', '_y')).sort_values('event_id').iloc[lo:hi]
    if not len(x): return pd.DataFrame()
    pr = Pair(row, tag); x = x.set_index('event_id'); out = []; ts = dict(zip(pr.V['x']['r'].event_ids.tolist(), pr.V['x']['r'].timestamps.tolist()))
    for ev, D in pr.events(x.index):
        r = x.loc[ev]; o = dict(event_id=ev, file=tag[-3:], ts=ts[ev])
        for v in 'xy':
            V = pr.V[v]; W, raw, ft = D[v]; e = r[f'p0_{v}'] + r[f'w_{v}'] * np.array([0, 1000.]); i, j = np.searchsorted(V['pos'], [e.min() - 4, e.max() + 4]); P = treat(window(W, raw, V['noise'], V['pos'], V['ch'], i, j, V['dead']), MODE)
            if len(P['W']) < 5: break
            q, m, c2 = muon_q(v, P, r[f'p0_{v}'], r[f'w_{v}'], r[f't0_{v}']); xm = r[f'p0_{v}'] + r[f'w_{v}'] * 400
            o.update({f'q_{v}': q.sum(), f'p0_{v}': r[f'p0_{v}'], f'pm_{v}': xm, f'w_{v}': r[f'w_{v}'], f't0_{v}': r[f't0_{v}'], f'tan_{v}': r[f'tan_theta_{v}'], f'chi2_{v}': c2, f'clip_{v}': bool(P['clip'].any()), f'dead_{v}': bool(P['bad'].any()), f'prof_{v}': q.astype(np.float32).tolist()})
        else: out.append(o)
    return pd.DataFrame(out)

if __name__ == '__main__':
    row = sys.argv[1]; c = fb.config(row); k = pd.read_parquet(f'{OUT}/bundles/{row}_events.candidates.parquet', columns=['event_id', 'acq_tag', 'plane']); k = k[k.plane == 'x']; have = {file_tag(p) for p in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, c.MX17_FEU_X)}
    J = [(row, t, i, i + 300) for t, g in k.groupby('acq_tag') if t in have for i in range(0, g.event_id.nunique(), 300)]; 
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 5) as ex: d = pd.concat(ex.map(jobm, J), ignore_index=True)
    d['Q'] = d.q_x + d.q_y; d['path'] = np.sqrt(1 + d.tan_x ** 2 + d.tan_y ** 2); d['Qn'] = d.Q / d.path; d['asym'] = (d.q_x - d.q_y) / d.Q; d.to_parquet(f"{OUT}/muons{'' if MODE == 'prod' else '2'}_{row}.parquet")
    print(len(d), d[['Q', 'Qn', 'asym', 'chi2_x', 'chi2_y', 'clip_x', 'clip_y']].astype(float).describe().T.round(3).to_string())
