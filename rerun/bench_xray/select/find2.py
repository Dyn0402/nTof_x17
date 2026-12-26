"""find2.py <row> [nproc] -- like ../find_blobs.py (same thresholds and columns), with three additions -> select/clusters2_<row>.parquet
 1. regions in which two deposits touch are split: two parts above a higher level that are separated in strips, one starting before the other and
    lasting beyond its maximum (two clumps of one inclined track follow each other in time and are not split) (split = 1)
 2. prof: charge of the region per 60 ns sample (32 numbers, region +- 2 strips, all samples), to compare the two views
 3. rtu: rms duration from the strips of the region that have no saturated sample (nan if they hold < 3 % of the charge)
 4. base: mean of the first 3 samples of the region's strips in units of their noise (afterglow, shifted baselines)
"""
import os, sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import find_blobs as F
from scipy import ndimage as ndi
S = np.ones((3, 3), int)

def split(w):
    """label image (1..k) of the parts of one region, k = 1 if there is one deposit"""
    a = w.max()
    for f in (.05, .1, .2, .3, .45):
        l, n = ndi.label(w > f * a, S)
        if n < 2: continue
        q = ndi.sum(w, l, np.arange(1, n + 1)); o = ndi.find_objects(l); g = [i for i in np.argsort(-q)[:4] if q[i] > .04 * w.sum() and o[i][1].stop - o[i][1].start >= 3]
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                A, B = o[g[i]], o[g[j]]; ov = min(A[1].stop, B[1].stop) - max(A[1].start, B[1].start)
                pa, pb = (w * (l == g[i] + 1)).sum(0).argmax(), (w * (l == g[j] + 1)).sum(0).argmax()
                if ov < 3 or not ((A[1].start <= B[1].start and A[1].stop > pb + 1) or (B[1].start <= A[1].start and B[1].stop > pa + 1)): continue
                t = slice(max(A[1].start, B[1].start), min(A[1].stop, B[1].stop)); u = (l == g[i] + 1)[:, t]; v = (l == g[j] + 1)[:, t]; ok = 0
                for k in range(u.shape[1]):
                    a1, b1 = np.flatnonzero(u[:, k]), np.flatnonzero(v[:, k])
                    if len(a1) and len(b1): ok += max(b1.min() - a1.max(), a1.min() - b1.max()) >= 2
                if ok < 3: continue
                s = np.where(l == g[i] + 1, 1, 0) + np.where(l == g[j] + 1, 2, 0); ix = ndi.distance_transform_edt(s == 0, return_distances=False, return_indices=True); return s[tuple(ix)] * (w > 0), 2
    return (w > 0).astype(int), 1

def job(a):
    from wft.io import FeuReader, strip_position_map
    row, path, feu, view, lo, hi = a; pm = strip_position_map(F.config(row))[feu]; rd = FeuReader(path); order = np.argsort(pm); order = order[np.isfinite(pm[order])]; pos = pm[order]
    noise = np.maximum(rd.noise[order], 3.)[:, None]; ids = rd.event_ids[lo:hi]; ts = dict(zip(rd.event_ids.tolist(), rd.timestamps.tolist())); out = []; P = []
    for ev, ft, W, raw in rd.iter_events(set(ids.tolist()), with_raw=True):
        W = W[order]; sat = raw[order] >= 3900; z = W / noise; nstr = int((z.max(1) > 6).sum())
        if nstr >= 150: out.append((ev, ts[ev], ft, view) + (0.,) * 18 + (False, nstr, 0, np.nan, 0.)); P.append(np.zeros(32, np.float32)); continue
        lab, n = ndi.label(z > F.LO, S)
        if not n: continue
        pk = ndi.maximum(z, lab, np.arange(1, n + 1)); sl = ndi.find_objects(lab)
        for i in np.flatnonzero(pk > F.HI):
            s0, t0 = sl[i]; w0 = W[s0, t0] * (lab[s0, t0] == i + 1); L, k = split(w0) if w0.sum() > 5000 and w0.shape[0] > 5 else ((w0 > 0).astype(int), 1)
            for c in range(1, k + 1):
                m0 = L == c; o = ndi.find_objects(m0.astype(int))
                if not o or o[0] is None: continue
                o = o[0]; s = slice(s0.start + o[0].start, s0.start + o[0].stop); t = slice(t0.start + o[1].start, t0.start + o[1].stop); m = m0[o]; w = w0[o] * m; q = w.sum()
                if q <= 0: continue
                st = np.arange(s.start, s.stop); tt = np.arange(t.start, t.stop); wt = w.sum(0); cs = w.sum(1) @ st / q; ct = wt @ tt / q; ws = w.sum(1); j = np.unravel_index(w.argmax(), w.shape); sm = sat[s, t] & m; un = ~sm.any(1); wu = w[un].sum(0); qu = wu.sum(); cu = wu @ tt / qu if qu > 0 else 0
                lo_, hi_ = (max(s.start - F.PADS, 0), s.stop + F.PADS) if k == 1 else (s.start, s.stop); pr = W[max(s.start - 2, 0):s.stop + 2].sum(0) if k == 1 else np.bincount(tt, wt, 32)[:32]
                bx = W[lo_:hi_, max(t.start - F.PADT0, 0):t.stop + F.PADT1].sum() if k == 1 else q; f3 = np.convolve(wt, np.ones(3))[1:-1].max() / q if len(wt) > 2 else 1.
                out.append((ev, ts[ev], ft, view, bx, q, w.max(), (w / noise[s]).max(), np.interp(cs, np.arange(len(pos)), pos), cs, ct, np.sqrt(max(ws @ (st - cs) ** 2 / q, 0)), np.sqrt(max(wt @ (tt - ct) ** 2 / q, 0)), s.start, s.stop, t.start, t.stop, t.start + j[1], f3, 0, 0, 0, bool(sm.any()), nstr, k - 1,
                            np.sqrt(max(wu @ (tt - cu) ** 2 / qu, 0)) if qu > .03 * q else np.nan, (W[s, :3].mean(1) / noise[s, 0]).mean())); P.append(np.resize(pr, 32).astype(np.float32))
    d = pd.DataFrame(out, columns='event_id ts ftst view q qr amp z pos strip t rs rt s0 s1 t0 t1 tpk f3 a b c sat nstr split rtu base'.split()).drop(columns=['a', 'b', 'c']); d['prof'] = [p.tolist() for p in P]; d['file'] = os.path.basename(path)[-11:-8]; return d

if __name__ == '__main__':
    from wft.io import subrun_files
    import uproot
    row = sys.argv[1]; c = F.config(row); J = []
    for feu, v in ((c.MX17_FEU_X, 'x'), (c.MX17_FEU_Y, 'y')):
        for p in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, feu): n = uproot.open(p)['nt'].num_entries; J += [(row, p, feu, v, i, min(i + 2000, n)) for i in range(0, n, 2000)]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 5) as ex: d = pd.concat(ex.map(job, J), ignore_index=True)
    d.to_parquet(f'{F.OUT}/select/clusters2_{row}.parquet'); print(row, len(J), 'jobs', len(d), d.groupby('view').event_id.nunique().to_dict(), 'split', d.split.sum())
