"""inject.py <row> <source model|data> [n per charge] [nproc] -- known points added to recorded muon events, found and fitted again -> inj_<row>_<source>.parquet
Host: events of muons_<row> (one clean muon). True charge Q0 = m x 21.8k x local... given in units of the median muon charge of the row (col m). Depth uniform over the column, separation from the muon exponential (mean 35 mm) from 3 mm, any direction.
model: point_resp of the fit itself (sl 5 ns, st2 0.01-0.04 mm2). data: the waveforms of a recorded, unclipped, isolated point (points_<row>), scaled, moved by whole strips and by at most 2 samples; its charge is the fitted one, so this tests scaling, clipping and overlap, not the absolute scale.
Clipping: raw + signal is cut at 4095, as in the ADC. The point is searched with the cluster finder of find_blobs.py and the loose candidate cuts of run_points.py."""
from run_muons import *
import run_points as rp
from scipy import ndimage as ndi
MS = [.23, .455, .7, .97, 1.22, 1.6, 2.2]          # 1.5, 3.0, 4.6, 6.4, 8.05, 10.6, 14.5 keV if the median muon is 6.6 keV

def clusters(W, raw, noise, pos, view, ev):
    z = W / np.maximum(noise, 3.)[:, None]; lab, n = ndi.label(z > fb.LO, np.ones((3, 3), int)); sat = raw >= 3900; out = []
    if not n: return out
    pk = ndi.maximum(z, lab, np.arange(1, n + 1)); sl = ndi.find_objects(lab); nstr = int((z.max(1) > 6).sum())
    for i in np.flatnonzero(pk > fb.HI):
        s, t = sl[i]; m = lab[s, t] == i + 1; w = W[s, t] * m; q = w.sum(); st = np.arange(s.start, s.stop); tt = np.arange(t.start, t.stop); cs = w.sum(1) @ st / q; ct = w.sum(0) @ tt / q; j = np.unravel_index(w.argmax(), w.shape)
        bx = W[max(s.start - 3, 0):s.stop + 3, max(t.start - 2, 0):t.stop + 5]
        out.append(dict(event_id=ev, ts=0, view=view, q=bx.sum(), z=pk[i], pos=np.interp(cs, np.arange(len(pos)), pos), strip=cs, t=ct, rt=np.sqrt(max(w.sum(0) @ (tt - ct) ** 2 / q, 0)), s0=s.start, s1=s.stop, t0=t.start, t1=t.stop, tpk=t.start + j[1], nstr=nstr, file='000'))
    return out

def cand_ev(L): return rp.select(pd.DataFrame(L))

def sources(row, tag):
    p = pd.read_parquet(f'{OUT}/points_{row}.parquet'); p = p[(p.file == tag[-3:]) & ~p.sat & p.Q.between(5000, 14000) & (p.asym.abs() < .2) & (p.slf_x < 25) & (p.slf_y < 40) & (p.st2f_x < .3) & (p.st2f_y < .4) & ~p.joint_x & ~p.joint_y & ~p.dead_x & ~p.dead_y & p.u.between(50, 700) & (p.nstr < 60)]; return p

def mksrc(a):
    row, tag = a; pr = Pair(row, tag); SP = []
    s = sources(row, tag)
    for ev, D in pr.events(s.event_id.unique()):
        for r in s[s.event_id == ev].to_dict('records'):
            o = {}
            for v in 'xy': i = int(np.abs(pr.V[v]['pos'] - r[f'p_{v}']).argmin()); w = D[v][0][max(i - 7, 0):i + 8]; o[v] = (w, i, r[f'q_{v}'], r[f'p_{v}'] - pr.V[v]['pos'][i], r[f'ta_{v}'])
            if o['x'][0].shape[0] == 15 and o['y'][0].shape[0] == 15: SP.append((o, r['u'], ev))
    pd.to_pickle(SP, f'{OUT}/src_{row}_{tag}.pkl'); return len(SP)

def jobi(a):
    row, tag, src, m, n, seed = a; rng = np.random.default_rng(seed); mu = pd.read_parquet(f'{OUT}/muons_{row}.parquet'); med = mu.Qn.median(); h = mu[(mu.file == tag[-3:]) & (mu.chi2_x < 60)]; h = h.sample(min(n, len(h)), random_state=seed).sort_values('event_id'); pr = Pair(row, tag); out = []; h = h.set_index('event_id'); SP = []
    if src == 'data':
        SP = pd.read_pickle(f'{OUT}/src_{row}_{tag}.pkl')
        if not SP: return pd.DataFrame()
    for ev, D in pr.events(h.index):
        r = h.loc[ev]; sep = 3 + rng.exponential(35); ph = rng.uniform(0, 2 * np.pi); T = dict(m=m, sep=sep, src=src); u = rng.uniform(0, 780); sel = SP[rng.integers(len(SP))] if SP else None; k = 0
        if sel: k = int(rng.integers(-2, 3)); u = sel[1] + 60 * k
        D2 = {}; bad = not 0 <= u <= 790
        for v, c in (('x', np.cos(ph)), ('y', np.sin(ph))):
            V = pr.V[v]; W, raw, ft = D[v]; W = W.copy(); raw = raw.astype(float); p = r[f'p0_{v}'] + r[f'w_{v}'] * u + sep * c; t0 = pr.t0(v, ft); q0 = m * med / 2
            if not V['pos'][8] < p < V['pos'][-9]: bad = True; break
            i = int(np.abs(V['pos'] - p).argmin()); a, b = i - 7, i + 8; S = np.zeros((len(V['pos']), NS))
            if src == 'model': S[a:b] = q0 * point_resp(v, V['pos'][a:b], p, t0 + u, 5., .01 if m < .6 else .04, u); ta = t0 + u
            else:
                w, _, qs, off, tas = sel[0][v]; f = m * med / (sel[0]['x'][2] + sel[0]['y'][2]); w2 = np.zeros_like(w)
                if k >= 0: w2[:, k:] = w[:, :NS - k]
                else: w2[:, :k] = w[:, -k:]; w2[:, k:] = w[:, -1:]
                S[a:b] = f * w2; q0 = f * qs; p = V['pos'][i] + off; ta = tas + 60 * k
            S[np.isin(V['ch'], V['dead'])] = 0; add = np.minimum(raw + S, 4095) - raw; add = np.where(S < 0, S, add); W += add; raw = raw + add; D2[v] = (W, raw, ft); T.update({f'q0_{v}': q0, f'p0t_{v}': p, f'ta0_{v}': ta, f'clipT_{v}': int((raw >= RAIL).sum())})
        if bad: continue
        T['u0'] = u; L = [z for v in 'xy' for z in clusters(D2[v][0], D2[v][1], pr.V[v]['noise'], pr.V[v]['pos'], v, ev)]; c, M = cand_ev(L); T['found'] = False
        g = c[((c.pos_x - T['p0t_x']).abs().fillna(0) < 3) & ((c.pos_y - T['p0t_y']).abs().fillna(0) < 3)]
        T['found_x'] = any(abs(z['pos'] - T['p0t_x']) < 3 and z['rt'] < 2.9 and z['z'] > 20 for z in L if z['view'] == 'x'); T['found_y'] = any(abs(z['pos'] - T['p0t_y']) < 3 and z['rt'] < 4.5 and z['z'] > 20 for z in L if z['view'] == 'y')
        if len(g):
            f = rp.fit_event(pr, ev, D2, g.head(1).to_dict('records'), M.iloc[0] if len(M) else None)
            if f: T.update(f[0]); T['found'] = bool(abs(T['p_x'] - T['p0t_x']) < 3 and abs(T['p_y'] - T['p0t_y']) < 3)
        T['event_id'] = ev; T['tag'] = tag; out.append(T)
    return pd.DataFrame(out)

if __name__ == '__main__':
    row, src = sys.argv[1:3]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 200; c = fb.config(row); mu = pd.read_parquet(f'{OUT}/muons_{row}.parquet', columns=['file']); T = [file_tag(p) for p in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, c.MX17_FEU_X)]; T = [t for t in T if (mu.file == t[-3:]).sum() > 100][:4]
    J = [(row, t, src, m, max(n // len(T), 1), 100 * i + j) for i, t in enumerate(T) for j, m in enumerate(MS)]
    with ProcessPoolExecutor(int(sys.argv[4]) if len(sys.argv) > 4 else 5) as ex:
        if src == 'data': print('sources', list(ex.map(mksrc, [(row, t) for t in T])), flush=True)
        d = pd.concat(ex.map(jobi, J), ignore_index=True)
    d['Q'] = d.q_x + d.q_y; d['Q0'] = d.q0_x + d.q0_y; d['sat'] = d.nclip_x + d.nclip_y > 0; d['R'] = d.Q / d.Q0; d.to_parquet(f'{OUT}/inj_{row}_{src}.parquet')
    f = d[d.found]; print(d.groupby('m').agg(n=('found', 'size'), eff=('found', 'mean'))); print(f.groupby(['m', 'sat']).R.agg(n='size', med='median', s68=lambda x: (x.quantile(.84) - x.quantile(.16)) / 2, lo=lambda x: x.quantile(.05), hi=lambda x: x.quantile(.95)).round(3))
