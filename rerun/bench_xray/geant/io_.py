"""io_.py -- read the per-track records of XrayScorer.hh"""
import numpy as np, pandas as pd, glob, os
W = os.environ.get('WORK_DATA', '/media/ucla/work') + '/nTof_x17/bench_xray/geant/'
DT = np.dtype([('ev', 'i4'), ('trk', 'i4'), ('par', 'i4'), ('pdg', 'i4'), ('vol', 'S20'), ('proc', 'S16')] + [(c, 'f4') for c in 'w ke ox oy oz e x y z sxx syy szz x0 x1 y0 y1 z0 z1 px py pz pmag'.split()])
def load(name):
    P = []; N = 0; off = 0
    for g in sorted(glob.glob(W + f'out/{name}.n') + glob.glob(W + f'out/{name}_s*.n')):
        b = g[:-2]; n = int(open(g).read())
        for f in glob.glob(b + '_t*.bin'):
            a = np.fromfile(f, DT); d = pd.DataFrame({k: a[k].astype(str) if a[k].dtype.kind == 'S' else a[k] for k in DT.names}); d['ev'] += off; P.append(d)
        off += n; N += n
    return pd.concat(P, ignore_index=True), N
