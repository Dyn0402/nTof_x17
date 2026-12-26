"""find_blobs.py <row> [nproc] -- every cluster of every bench event, from the full waveforms of all strips (no zero suppression, no reference track).

In each view the 512 strips x 32 samples picture (pedestal and common mode removed, strips in position order) is thresholded at 4 sigma, and
connected regions with a peak above 8 sigma are kept. One row per region -> $WORK_DATA/nTof_x17/bench_xray/clusters_<row>.parquet:
charge in a box around the region (q), charge of the region alone (qr), peak, centroid and extent in strips and samples, saturation flag.
"""
import os, sys, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [R, R + '/mx_june_cosmic_qa']
OUT = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'nTof_x17/bench_xray')
LO, HI, PADS, PADT0, PADT1 = 4., 8., 3, 2, 5
KEYS = {'A1': 'sat_det3', 'A2': 'p2_det3', 'B': 'g_det2', 'A3': 'g_det3', 'C': 'g_det6_long', 'D': 'g_det7_long', 'E': 'g_det4'}

def config(row):
    from qa_config import get_config
    c = get_config(KEYS[row] if row != 'A2' else 'sat_det3')
    if row == 'A2': c.RUN, c.SUB_RUN = 'mx17_det3_p2_det1_overnight_6-27-26', 'long_run_p2_det1_sanity_check'
    c.BASE_PATH = OUT + '/june_tests/'; return c       # the fetched copies (fetch.py), not the partial local mirror


def job(a):
    from scipy import ndimage as ndi
    from wft.io import FeuReader, strip_position_map
    key, path, feu, view, lo, hi = a
    cfg = config(key); pm = strip_position_map(cfg)[feu]
    rd = FeuReader(path); order = np.argsort(pm); order = order[np.isfinite(pm[order])]; pos = pm[order]
    noise = np.maximum(rd.noise[order], 3.)[:, None]; ids = rd.event_ids[lo:hi]; ts = dict(zip(rd.event_ids.tolist(), rd.timestamps.tolist())); S = np.ones((3, 3), int); out = []
    for ev, ft, W, raw in rd.iter_events(set(ids.tolist()), with_raw=True):
        W = W[order]; sat = raw[order] >= 3900; z = W / noise; lab, n = ndi.label(z > LO, S)
        if not n: continue
        pk = ndi.maximum(z, lab, np.arange(1, n + 1)); sl = ndi.find_objects(lab); nstr = int((z.max(1) > 6).sum())
        for i in np.flatnonzero(pk > HI):
            s, t = sl[i]; m = lab[s, t] == i + 1; w = W[s, t] * m; q = w.sum(); st = np.arange(s.start, s.stop); tt = np.arange(t.start, t.stop); ws = w.sum(1); wt = w.sum(0); cs = ws @ st / q; ct = wt @ tt / q
            bx = W[max(s.start - PADS, 0):s.stop + PADS, max(t.start - PADT0, 0):t.stop + PADT1]; j = np.unravel_index(w.argmax(), w.shape); f3 = np.convolve(wt, np.ones(3))[1:-1].max() if len(wt) > 2 else q
            out.append((ev, ts[ev], ft, view, bx.sum(), q, w.max(), pk[i], np.interp(cs, np.arange(len(pos)), pos), cs, ct, np.sqrt(max(ws @ (st - cs) ** 2 / q, 0)), np.sqrt(max(wt @ (tt - ct) ** 2 / q, 0)), s.start, s.stop, t.start, t.stop, t.start + j[1], f3 / q, bool((sat[s, t] & m).any()), nstr))
    d = pd.DataFrame(out, columns='event_id ts ftst view q qr amp z pos strip t rs rt s0 s1 t0 t1 tpk f3 sat nstr'.split()); d['file'] = os.path.basename(path)[-11:-8]; return d

if __name__ == '__main__':
    from wft.io import subrun_files
    import uproot
    row = sys.argv[1]; c = config(row); J = []
    for feu, v in ((c.MX17_FEU_X, 'x'), (c.MX17_FEU_Y, 'y')):
        for p in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, feu):
            n = uproot.open(p)['nt'].num_entries; J += [(row, p, feu, v, i, min(i + 2000, n)) for i in range(0, n, 2000)]
    print(len(J), 'jobs', flush=True)
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 10) as ex: d = pd.concat(ex.map(job, J), ignore_index=True)
    d.to_parquet(f'{OUT}/clusters_{row}.parquet'); print(len(d), d.groupby('view').event_id.nunique())
