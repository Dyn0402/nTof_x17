"""sheet.py <out prefix> <csv with row,file,event_id[,strip_x,strip_y,label]> [ncol events] -- event displays, 12 per page: x and y view, zoom around the deposit (or the whole board if no strip is given)"""
import sys, numpy as np, pandas as pd, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import find_blobs as F
from wft.io import FeuReader, strip_position_map, subrun_files
from concurrent.futures import ProcessPoolExecutor
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def get(a):
    row, f, ids = a; c = F.config(row); pm = strip_position_map(c); o = {}
    for v, u in (('x', c.MX17_FEU_X), ('y', c.MX17_FEU_Y)):
        p = [q for q in subrun_files(c.BASE_PATH, c.RUN, c.SUB_RUN, u) if q[-11:-8] == f][0]; r = FeuReader(p); s = np.argsort(pm[u]); s = s[np.isfinite(pm[u][s])]
        for e, ft, W in r.iter_events(set(ids)): o[(row, f, e, v)] = (W[s] / 1).astype(np.float32)
    return o
def waves(t):
    J = [(r, f, g.event_id.astype(int).tolist()) for (r, f), g in t.groupby(['row', 'file'])]; D = {}
    with ProcessPoolExecutor(4) as ex:
        for o in ex.map(get, J): D.update(o)
    return D
if __name__ == '__main__':
    t = pd.read_csv(sys.argv[2], dtype={'file': str}); t['file'] = t.file.str.zfill(3); D = waves(t); H = 45
    for k in range(0, len(t), 12):
        fig, ax = plt.subplots(4, 6, figsize=(21, 14)); A = ax.reshape(-1, 2)
        for a, r in zip(A, t.iloc[k:k + 12].itertuples()):
            for b, v in zip(a, 'xy'):
                W = D.get((r.row, r.file, r.event_id, v)); s = getattr(r, 'strip_' + v, np.nan); m = getattr(r, 'mu_strip_' + v, np.nan)
                if W is None: continue
                b.imshow(np.arcsinh(W.T / 25), aspect='auto', origin='lower', cmap='RdBu_r', vmin=-5.5, vmax=5.5, interpolation='nearest')
                if np.isfinite(s): 
                    lo, hi = (min(s, m) - 25, max(s, m) + 25) if np.isfinite(m) and abs(m - s) < 60 else (s - H, s + H); b.set_xlim(lo, hi); b.plot([s], [31], 'gv', ms=9, clip_on=False)
                b.set_title(f'#{r.Index} {v} ' + (str(getattr(r, 'label', '')) if v == 'x' else f'{r.row}/{r.file}/{r.event_id}'), fontsize=10)
        fig.tight_layout(); fig.savefig(f'{sys.argv[1]}_{k // 12:02d}.png', dpi=60); plt.close(fig)
