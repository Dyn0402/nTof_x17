"""run_points.py <row> [nproc] -- fits every compact candidate of clusters_<row>.parquet -> points_<row>.parquet (columns: see COLS in FINDINGS.txt)
Loose candidate (kind 'pair'): a cluster pair x-y, rms duration < 2.9 samples in x (no cut on the duration in y: the RC tail makes early points long there), <= 25 strips,
onsets within 3 samples, |charge asymmetry| < 0.45, peak > 20 sigma in both, < 150 strips above 6 sigma in the event.
kind 'x' / 'y': only that view has a separate cluster; in the other view the point is looked for under the muon, at the same arrival time, by a joint fit (position scan, then muon and point refitted in turn)."""
from ptlib import *
import pandas as pd, warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
import find_blobs as fb, low
low.patch(fb)
from wft.io import FeuReader, strip_position_map, subrun_files, file_tag
from wft.reco import t0_prior_for
BX = os.path.dirname(OUT)

def select(d):
    """(candidates, muon of each event) from a cluster table"""
    d = d[(d.nstr < 150) & (d.z > 20)]; K = ['event_id', 'file']; p = d[d.view == 'x'].merge(d[d.view == 'y'], on=K, suffixes=('_x', '_y')); a = (p.q_x - p.q_y) / (p.q_x + p.q_y); on = (p.t0_x - p.t0_y).abs() <= 3
    mu = p[(p.t1_x - p.t0_x >= 13) & (p.rt_x > 2.9) & (a.abs() < .5) & on].copy(); mu['Q'] = mu.q_x + mu.q_y; mu = mu.sort_values('Q', ascending=False).drop_duplicates(K)
    c = p[(p.rt_x < 2.9) & (p.s1_x - p.s0_x <= 25) & (p.s1_y - p.s0_y <= 25) & on & (a.abs() < .45) & (p.q_x + p.q_y > 1500)].copy(); c = c.merge(mu[K + ['s0_x', 's0_y']].rename(columns={'s0_x': 'mx', 's0_y': 'my'}), on=K, how='left'); c = c[(c.s0_x != c.mx) & (c.s0_y != c.my)].drop(columns=['mx', 'my']); c['kind'] = 'pair'; c['qs'] = c.q_x + c.q_y; c = c.sort_values('qs', ascending=False).drop_duplicates(K + ['s0_x']).drop_duplicates(K + ['s0_y']).drop(columns='qs'); O = [c]
    for v, w in (('x', 'y'), ('y', 'x')):
        e = d[(d.view == v) & (d.q > 5000) & (d.z > 40) & (d.nstr < 60) & (d.s1 - d.s0 <= 25)]; e = e[e.rt < 2.9] if v == 'x' else e
        e = e.merge(mu[K + ['s0_x', 's1_x', 's0_y', 's1_y', 'q_x', 'q_y']], on=K); e = e[(e.s0 != e[f's0_{v}'])]; u = pd.MultiIndex.from_frame(c[K + [f's0_{v}']]); e = e[~pd.MultiIndex.from_frame(e[K + ['s0']]).isin(u)]
        e = e[e.q < 1.5 * e[f'q_{w}']]; o = e[K + ['ts', 'nstr']].rename(columns={'ts': 'ts_x', 'nstr': 'nstr_x'}); o['nstr_y'] = o.nstr_x
        for k in ('strip', 'pos', 'tpk', 'q', 'rt', 's0', 's1'): o[f'{k}_{v}'] = e[k]; o[f'{k}_{w}'] = np.nan
        o['kind'] = v; O.append(o)
    return pd.concat(O, ignore_index=True), mu

def cfile(row): return f'{BX}/clusters_{row}.parquet' if len(row) < 4 else f'{OUT}/clusters_{row}.parquet'

def candidates(row):
    """Rows other than Runs 1 and 2 also get a cheap cut on the cluster shape, which keeps 97 % (pair, x) and ~75 % (y) of the point-like fits of Run 1 and saves most of the time:
    <= 13 strips in x, <= 16 in y, rise 2-8 samples (y seeds 2-6), box charge above 0.15 (hidden: 0.2) of the median muon cluster."""
    d = pd.read_parquet(cfile(row)); c, mu = select(d)
    if row in ('A1', 'A2'): return c, mu
    r = d.drop_duplicates(['event_id', 'file', 'view', 's0', 'q']); ok = np.ones(len(c), bool); hid = (c.kind != 'pair').to_numpy()
    for v, w in (('x', 13), ('y', 16)):
        k = (c.kind.isin(['pair', v])).to_numpy(); t = c.merge(r[r.view == v][['event_id', 'file', 's0', 'q', 't0']].rename(columns={'s0': f's0_{v}', 'q': f'q_{v}', 't0': 'ton'}), on=['event_id', 'file', f's0_{v}', f'q_{v}'], how='left').ton.to_numpy()
        rise = c[f'tpk_{v}'].to_numpy() - t; ok &= ~k | ((c[f's1_{v}'] - c[f's0_{v}'] <= w).to_numpy() & (rise >= 2) & (rise <= np.where((v == 'y') & hid, 6, 8)) & (c[f'q_{v}'] > np.where(hid, .2, .15) * mu[f'q_{v}'].median()).to_numpy())
    if len(row) > 3: ok &= ~hid          # low-voltage sub-runs: separate clusters in both views only
    return c[ok].reset_index(drop=True), mu

def slope(W, s0, s1, pos):
    w = np.clip(W[max(s0 - 2, 0):s1 + 2], 0, None); x = pos[max(s0 - 2, 0):s1 + 2]; q = w.sum(0); k = q > .15 * q.max(); t = TS[k]; c = (w[:, k] * x[:, None]).sum(0) / q[k]
    return np.polyfit(t, c, 1, w=np.sqrt(q[k])) if k.sum() > 3 else (0., x[w.sum(1).argmax()])

class Pair:
    """both views of one file pair, strips in position order"""
    def __init__(s, row, tag):
        c = fb.config(row); s.cal = use(row); pm = strip_position_map(c); s.V = {}
        for v, f in (('x', c.MX17_FEU_X), ('y', c.MX17_FEU_Y)):
            r = FeuReader([q for q in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, f) if q.endswith(f'_{tag}_{f:02d}.root')][0]); o = np.argsort(pm[f]); o = o[np.isfinite(pm[f][o])]
            s.V[v] = dict(r=r, o=o, pos=pm[f][o], noise=r.noise[o], ch=o, dead=np.array(sorted(s.cal.dead.get(v, [])), int))
    def events(s, ids):
        ids = set(map(int, ids)); ix = s.V['x']['r'].iter_events(ids, with_raw=True); iy = {}
        gy = s.V['y']['r'].iter_events(ids, with_raw=True); ys = {}
        for e, ft, W, raw in ix:
            while e not in ys:
                n = next(gy, None)
                if n is None or n[0] > e:
                    if n is not None: ys[n[0]] = n
                    break
                ys[n[0]] = n
            if e in ys:
                y = ys.pop(e); yield e, {'x': (W[s.V['x']['o']], raw[s.V['x']['o']], ft), 'y': (y[2][s.V['y']['o']], y[3][s.V['y']['o']], y[1])}
            for k in [k for k in ys if k < e]: ys.pop(k)
    def t0(s, v, ft):
        t = t0_prior_for(s.cal, v, ft); return t[0] if t else 300.

def fit_event(pr, ev, D, rows, mu):
    """all candidates (rows: iterable with strip/t/... per view) of one event -> list of dicts"""
    out = []; MM = {}
    def getM(v):
        if v in MM: return MM[v]
        MM[v] = None
        if mu is not None:
            V = pr.V[v]; W, raw, ft = D[v]; s0, s1 = int(mu[f's0_{v}']), int(mu[f's1_{v}'])
            if s1 - s0 <= 60:
                P = window(W, raw, V['noise'], V['pos'], V['ch'], s0 - 6, s1 + 6, V['dead']); t0 = pr.t0(v, ft); b = slope(W, s0, s1, V['pos'])
                try: f = fit_muon(v, P, b[1] + b[0] * (t0 + 110), b[0], t0); q, m, c2 = muon_q(v, P, f['p0'], f['w'], f['t0']); MM[v] = (f['p0'], f['w'], f['t0'], q.sum(), c2, bool(P['clip'].any()), s0, s1)
                except Exception: pass
        return MM[v]
    for c in rows:
        o = dict(event_id=ev, file=c['file'], ts=c.get('ts_x'), nstr=max(c['nstr_x'], c['nstr_y']), ftst=D['x'][2], kind=c['kind']); good = True; ta1 = None
        for v in {'pair': 'xy', 'x': 'xy', 'y': 'yx'}[c['kind']]:
            V = pr.V[v]; W, raw, ft = D[v]; t0 = pr.t0(v, ft); hid = c['kind'] != 'pair' and v != c['kind']; m = getM(v) if hid else None
            if hid and m is None: good = False; break
            try:
                if hid:
                    P = window(W, raw, V['noise'], V['pos'], V['ch'], m[6] - 6, m[7] + 6, V['dead']); mm = m[:3]; ta = ta1 + t0 - o['t0_' + c['kind']]; qe = o['q_' + c['kind']]; P0 = P
                    for it in range(3):
                        B = wm.build_matrix(v, P['pos'], *mm, wm.HYPER); B = B[:, B.max(0) > .02 * B.max()]; sg = sigma(P, P['W']); best = None
                        for p in (np.arange(P['pos'][3], P['pos'][-4], .8) if it == 0 else [b['p']]):
                            q, mo, r, _ = solve(np.hstack([point_resp(v, P['pos'], p, ta, 0., 0., ta - t0).reshape(-1, 1), B]), P, sg, 2); x2 = (r ** 2).sum() + ((q[0] / qe - 1) / .3) ** 2
                            if best is None or x2 < best[0]: best = (x2, p)
                        b = fit_point(v, P, best[1], ta, t0, mm, False, ta)
                        S = dict(P, W=np.where(P['clip'], P['W'], P['W'] - b['pt'])); xp = b['p']; ff = fit_muon(v, S, mm[0], mm[1], t0); mm = (ff['p0'], ff['w'], ff['t0'])
                    q, mo, r, _ = solve(B, P, sg, 3); o[f'dchi2_{v}'] = (r ** 2).sum() / max(len(r) - 27, 1) - b['chi2']; b = fit_point(v, P, b['p'], ta, t0, mm, False, ta); a = fit_point(v, P, b['p'], ta, t0, mm, True); m = (*mm, b['qmu'], b['chi2'], bool(P['clip'].any()))
                else:
                    i = int(round(c[f'strip_{v}'])); s0 = int(c[f's0_{v}']); s1 = int(c[f's1_{v}']); P = window(W, raw, V['noise'], V['pos'], V['ch'], min(i - 7, s0 - 3), max(i + 8, s1 + 3), V['dead']); mm = None
                    if mu is not None and mu[f's1_{v}'] + 3 > min(i - 7, s0 - 3) and mu[f's0_{v}'] - 3 < max(i + 8, s1 + 3): m = getM(v)
                    if m is not None:
                        xx = m[0] + m[1] * np.linspace(0, 900, 10)
                        if (xx.max() > P['pos'].min() - 1.5) & (xx.min() < P['pos'].max() + 1.5): mm = m[:3]; P = window(W, raw, V['noise'], V['pos'], V['ch'], min(i - 7, m[6] - 3), max(i + 8, m[7] + 3), V['dead'])
                    a = fit_point(v, P, float(c[f'pos_{v}']), c[f'tpk_{v}'] * 60. - 140., t0, mm, True); b = fit_point(v, P, a['p'], a['ta'], t0, mm, False); ta1 = b['ta']
                    if c['kind'] != 'pair' and (a['sl'] > 60 or a['st2'] > 1 or b['q'] < 300 or a['chi2n'] > 600): good = False; break
            except Exception as e: good = False; break
            for k in ('q', 'p', 'ta', 'sl', 'st2', 'chi2', 'chi2n'): o[f'{k}f_{v}'] = a[k]
            for k in ('q', 'p', 'ta', 'chi2', 'chi2n', 'nclip', 'nclipstrip', 'fclip'): o[f'{k}_{v}'] = b[k]
            o[f't0_{v}'] = t0; o[f'u_{v}'] = b['ta'] - t0; o[f'joint_{v}'] = mm is not None; o[f'hid_{v}'] = hid; o[f'raw_q_{v}'] = c[f'q_{v}']; o[f'rt_{v}'] = c[f'rt_{v}']; o[f'dead_{v}'] = bool(P['bad'][np.abs(P['pos'] - b['p']) < 2].any())
            if m is not None: o[f'mu_p0_{v}'], o[f'mu_w_{v}'], o[f'mu_t0_{v}'], o[f'mu_q_{v}'], o[f'mu_chi2_{v}'], o[f'mu_clip_{v}'] = m[:6]; o[f'd_{v}'] = b['p'] - (m[0] + m[1] * o[f'u_{v}'])
        if not good: continue
        for v in 'xy':
            m = getM(v) if f'mu_p0_{v}' not in o else None
            if m is not None: o[f'mu_p0_{v}'], o[f'mu_w_{v}'], o[f'mu_t0_{v}'], o[f'mu_q_{v}'], o[f'mu_chi2_{v}'], o[f'mu_clip_{v}'] = m[:6]; o[f'd_{v}'] = o[f'p_{v}'] - (m[0] + m[1] * o[f'u_{v}'])
        out.append(o)
    return out

def job(a):
    row, tag, lo, hi = a; c, mu = candidates(row); f3 = tag[-3:]; c = c[c.file == f3]; ids = sorted(c.event_id.unique())[lo:hi]
    if not ids: return pd.DataFrame()
    pr = Pair(row, tag); mu = mu[mu.file == f3].set_index('event_id'); g = c[c.event_id.isin(ids)].groupby('event_id'); out = []
    for ev, D in pr.events(ids): out += fit_event(pr, ev, D, g.get_group(ev).to_dict('records'), mu.loc[ev] if ev in mu.index else None)
    return pd.DataFrame(out)

def finish(d, row):
    cal = CalibrationBundle.load(f'{OUT}/bundles/{row}'); d['row'] = row; d['Q'] = d.q_x + d.q_y; d['asym'] = (d.q_x - d.q_y) / d.Q; d['sat'] = (d.nclip_x + d.nclip_y) > 0
    d['u'] = (d.u_x + d.u_y) / 2; d['z'] = d.u * cal.v_drift * 1e-3; d['r_mu'] = np.hypot(d.get('d_x', np.nan), d.get('d_y', np.nan)); return d

if __name__ == '__main__':
    os.environ['OMP_NUM_THREADS'] = '1'; row = sys.argv[1]; c = fb.config(row); T = [file_tag(p) for p in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, c.MX17_FEU_X)]; q, mu = candidates(row)
    J = [(row, t, i, i + 40) for t in T for i in range(0, q[q.file == t[-3:]].event_id.nunique(), 40)]; print(len(q), 'candidates', len(J), 'jobs', flush=True)
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 5) as ex: d = pd.concat(ex.map(job, J), ignore_index=True)
    d = finish(d, row); d.to_parquet(f'{OUT}/points_{row}.parquet'); print(len(d), d[['Q', 'asym', 'u_x', 'u_y', 'slf_x', 'slf_y', 'st2f_x', 'st2f_y', 'chi2_x', 'chi2_y', 'r_mu']].describe().T.round(3).to_string())
