"""copper.py -- can uneven copper plating or etching of the pads (L4, 9 um foil plated to 30 um) make the X asymmetry?

2-D electrostatics across the X columns: FR4 to the L5 copper 100 um below, pads of 680 um on 780 um, insulator 53 um above the
pads, 150 um of gas, mesh. psi_n(x) = weighting potential of pad n at the surface where the electrons land. Resistive strips are left
out on purpose (copper alone). A charge cloud (Gaussian) is put around a track uniform over the pads; the peak column is the one
with the most charge; a1 = (Q+1 - Q-1)/Q0, s1 = (Q+1 + Q-1)/Q0.
Cases: (1) nominal; (2) ALL pads etched more on one side (an edge 30 um back, or a wedge-shaped edge), the most a directed
bath can do; (3) a thickness / width gradient over the board; (4) all pads narrower or thicker (the sharing only).
"""
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
H = 2.5                       # um grid
NP = 7                       # pads in the (periodic) box
P = 780.
EPS = dict(fr4=4.4, ins=3.6, gas=1.)
LOW, GAS = 100., 150.


def psi(left=50., right=50., wl=0., wr=0., t=30., ins=53., dw=None, dt=None):
    """weighting potential at the surface for each pad. left/right: half gaps; wl/wr: foot of a wedge edge; dw, dt: per-pad changes"""
    nx = int(NP * P / H); x = (np.arange(nx) + .5) * H
    top = LOW + 30. + ins; nz = int(round((top + GAS) / H)); z = (np.arange(nz) + .5) * H
    eps = np.where(z < LOW, EPS['fr4'], np.where(z < top, EPS['ins'], 1.))[:, None] * np.ones(nx)
    cond = -np.ones((nz, nx), int)
    for n in range(NP):
        xx = x - n * P
        w = 0 if dw is None else dw[n]; tt = t + (0 if dt is None else dt[n])
        for k in np.flatnonzero((z > LOW) & (z < LOW + tt)):
            f = (z[k] - LOW) / tt
            cond[k, (xx > left + w / 2 + wl * f) & (xx < P - right - w / 2 - wr * f)] = n
    idx = np.arange(nz * nx).reshape(nz, nx)
    I, Jj, V = [], [], []
    ex = 2 * eps * np.roll(eps, -1, 1) / (eps + np.roll(eps, -1, 1))
    I.append(idx.ravel()); Jj.append(np.roll(idx, -1, 1).ravel()); V.append(ex.ravel())
    ez = 2 * eps[1:] * eps[:-1] / (eps[1:] + eps[:-1])
    I.append(idx[:-1].ravel()); Jj.append(idx[1:].ravel()); V.append(ez.ravel())
    I, Jj, V = map(np.concatenate, (I, Jj, V))
    A = coo_matrix((np.r_[V, V], (np.r_[I, Jj], np.r_[Jj, I])), shape=(nz * nx,) * 2).tocsr()
    D = np.asarray(A.sum(1)).ravel(); D[idx[0]] += 2 * eps[0]; D[idx[-1]] += 2 * eps[-1]     # grounded L5 and mesh
    c = cond.ravel(); fr = c < 0
    L = splu((coo_matrix((D[fr], (np.arange(fr.sum()),) * 2)) - A[fr][:, fr]).tocsc())
    ks = int(round(top / H)) - 1
    out = []
    for n in range(NP):
        v = (c == n).astype(float)
        v[fr] = L.solve(A[fr][:, ~fr] @ v[~fr])
        out.append(.5 * (v.reshape(nz, nx)[ks] + v.reshape(nz, nx)[ks + 1]))
    return x, np.array(out)


def obs(x, ps, sig):
    m = NP // 2
    t = (np.arange(-390, 390) + .5) * 1.5 + (m + .5) * P          # symmetric about the centre of pad m
    G = np.exp(-.5 * ((x[None] - t[:, None]) / sig) ** 2); G /= G.sum(1, keepdims=True)
    q = G @ ps.T; k = q.argmax(1) == m; q = q[k]                            # ties cannot occur: no track sits on a pad border
    return np.mean((q[:, m + 1] + q[:, m - 1]) / q[:, m]), np.mean((q[:, m + 1] - q[:, m - 1]) / q[:, m])


if __name__ == '__main__':
    n = np.arange(NP) - NP // 2
    frac = .20 * P / 400e3                              # 20 % change over the 400 mm board, per column
    cases = {'nominal': {}, 'one edge 30 um back on every pad': dict(right=80.), 'one edge a 30 um wedge on every pad': dict(wr=30.),
             'thickness gradient, 20 % over the board (exaggerated x1000)': dict(dt=30 * frac * 1000 * n),
             'pad width gradient, 60 um over the board (exaggerated x200)': dict(dw=60 * P / 400e3 * 200 * np.clip(n, -3, 3)),
             'all pads 60 um narrower': dict(left=80., right=80.), 'copper 40 um': dict(t=40.), 'insulator 44 um': dict(ins=44.), 'insulator 58 um': dict(ins=58.)}
    res = {}
    for k, kw in cases.items():
        x, ps = psi(**kw)
        r = {s: obs(x, ps, s) for s in (200., 350.)}
        res[k] = {str(int(s)): list(map(float, v)) for s, v in r.items()}
        print(f"{k:66s}", ' '.join(f"sig {int(s)}: s1 {v[0]:.4f} a1 {v[1]:+.4f}" for s, v in r.items()), flush=True)
    json.dump(res, open('results/copper.json', 'w'), indent=1)
