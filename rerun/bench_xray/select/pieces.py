"""pieces.py -- control: what do pieces of real muon tracks look like after the same charge scale?  (a) every 4- and 6-sample window of single muons, a point's drift extent after the pulse shape; (b) tracks clipped at the y sides (points of the excluded strips)"""
import numpy as np, pandas as pd, cuts as C
e = np.arange(0, 1.65, .1); M = []; E = []
for r in ('A1', 'A2'):
    c, p, f = C.select(r); M.append(p[p.is_mu & (p.nreg == 1) & (p.E > 0)]); q = p[p.rtp.between(C.RT_LO, C.RT_PT) & (p.rs_x < C.RSX) & (p.rs_y < C.RSY) & ~p.is_mu & (p.nreg <= C.NREG) & p.strip_x.between(*C.XF) & (p.strip_y.between(18, 32) | p.strip_y.between(474, 494))]; E.append(q)
m = pd.concat(M); P = np.clip(np.stack(m.prof_x), 0, None); s = P.sum(1)
for w in (4, 6):
    a = np.concatenate([P[:, k:k + w].sum(1) / s * m.E.to_numpy() for k in range(6, 20 - w)]); h = np.histogram(a, e)[0]; print(f'pieces of {w} samples, share per 0.1:', (h / h.sum()).round(3).tolist()); b = P.max(1); 
k = np.lib.stride_tricks.sliding_window_view(P[:, 4:22], 5, axis=1).sum(2).max(1) / s * m.E.to_numpy(); h = np.histogram(k, e)[0]; print('densest 5 samples of each muon (delta-ray clumps), share:', (h / h.sum()).round(3).tolist())
q = pd.concat(E); print('clipped at the y sides', len(q), np.histogram(q.E, e)[0].tolist(), 'with a muon elsewhere', np.histogram(q[q.mu].E, e)[0].tolist())
