"""Pillar-lattice folding: shared helpers.

Pillar grid (3498A_bulk.gbr): 85 x 85 on 4.68 mm = 6 strip pitches, spanning +-196.56 mm about the board centre.  In the
strip frame (strip i at 0.78 i mm, centre 199.29 mm) every pillar sits at 2.73 mm (mod 4.68) in both views: the border
between strips 3 and 4 of each group of six.  The phase is therefore predicted, not fitted (external fact: the Gerber).
"""
import numpy as np
PITCH = 4.68
PHASE = (0.78 * 511 / 2 - 196.56) % PITCH       # 2.73 mm
NB = 24                                          # bins per cell side (0.195 mm)


def wrap(u, p=PITCH):
    return (u + p / 2) % p - p / 2


def fold(x, y, w, p=PITCH, phase=(PHASE, PHASE), nb=NB, minn=15):
    """Residual of w from the local mean over one lattice cell (sliding box of exactly one period, so that everything
    slower than the lattice is removed), folded on the cell.  Returns (mean, err, n) maps and the per-event residual."""
    b = p / nb
    x0, y0 = x.min(), y.min()
    i, j = ((x - x0) / b).astype(int), ((y - y0) / b).astype(int)
    S = (i.max() + 1, j.max() + 1)
    N = np.zeros(S); W = np.zeros(S)
    np.add.at(N, (i, j), 1); np.add.at(W, (i, j), w)
    def box(a):
        c = np.zeros((a.shape[0] + 1, a.shape[1] + 1)); c[1:, 1:] = a.cumsum(0).cumsum(1)
        h = nb // 2
        i0 = np.clip(np.arange(S[0]) - h, 0, S[0]); i1 = np.clip(np.arange(S[0]) + h, 0, S[0])
        j0 = np.clip(np.arange(S[1]) - h, 0, S[1]); j1 = np.clip(np.arange(S[1]) + h, 0, S[1])
        return c[np.ix_(i1, j1)] - c[np.ix_(i0, j1)] - c[np.ix_(i1, j0)] + c[np.ix_(i0, j0)]
    n, m = box(N), box(W)
    mu = m[i, j] / np.maximum(n[i, j], 1)
    r = w - mu
    ok = n[i, j] >= minn
    fx, fy = wrap(x - phase[0], p), wrap(y - phase[1], p)
    return fx, fy, r, mu, ok


def radial(fx, fy, r, mu, ok, edges):
    d = np.hypot(fx, fy); out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = ok & (d >= a) & (d < b)
        n = m.sum(); out.append((0.5 * (a + b), r[m].mean() if n else np.nan, r[m].std() / np.sqrt(max(n, 1)), n))
    return np.array(out)


def lattice_z(x, y, r, p=PITCH, phase=(PHASE, PHASE), sig=0.35):
    """Matched filter at the predicted phase: correlation of r with a Gaussian dip of width sig on the lattice.
    Returns (dip amplitude, error): r = -A * (T - <T>)."""
    d2 = wrap(x - phase[0], p) ** 2 + wrap(y - phase[1], p) ** 2
    T = np.exp(-d2 / (2 * sig * sig)); T = T - T.mean(); rr = r - r.mean()
    s = (T * T).sum(); A = -(T * rr).sum() / s
    return A, rr.std() / np.sqrt(s)
