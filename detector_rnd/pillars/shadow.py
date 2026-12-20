"""Shadow regression: measured charge against the charge fraction a pillar of radius R would shadow.

A track at mesh position (x0, y0) with slopes (tx, ty) puts the charge of depth z on the mesh around (x0 + tx z, y0 + ty z)
with a Gaussian width sigma(z)^2 = s_pos^2 + D2 z (diffusion, plus the position error of the fit).  The shadowed fraction
is T = <P(land within R of a pillar)>_z.  Regression: r = ln q - smooth gain map = c - a T.  a = 1: every electron that
lands on a pillar is lost.  a = 0: none is.
Null: the same regression with the lattice moved to the 35 other pad corners (no pillar there), which carries every
strip-level systematic; the error quoted is the rms of those 35."""
import numpy as np
from scipy.stats import ncx2
PITCH = 4.68; PHASE = 0.78 * 511 / 2 - 196.56; S = 0.78
NZ = 12
class Shadow:
    def __init__(self, R, D2, gap=30.0, s_pos=0.0):
        self.z = (np.arange(NZ) + .5) * gap / NZ; self.d = np.linspace(0, 3.4, 171); self.tab = []
        for z in self.z:
            s2 = s_pos ** 2 + D2 * z; self.tab.append(ncx2.cdf(R * R / s2, 2, self.d ** 2 / s2))
        self.tab = np.array(self.tab)
    def __call__(self, x, y, tx, ty, dx=0., dy=0., pitch=PITCH):
        T = np.zeros(len(x))
        for z, t in zip(self.z, self.tab):
            u = (x + tx * z - PHASE - dx + pitch / 2) % pitch - pitch / 2
            v = (y + ty * z - PHASE - dy + pitch / 2) % pitch - pitch / 2
            T += np.interp(np.hypot(u, v), self.d, t)
        return T / NZ
def smooth_resid(x, y, q, grp, cell=20., it=2, clip=(-1.5, 1.5)):
    """ln q minus a bilinear-ish gain map per group: group median, then cell medians (cell mm), clipped."""
    r = q.copy()
    for g in np.unique(grp):
        m = grp == g; r[m] -= np.median(r[m])
    i = (x // cell).astype(int); j = (y // cell).astype(int); k = (i + 5) * 100 + (j + 5)
    for off in range(it):
        k = ((x + off * cell / 2) // cell + 5).astype(int) * 100 + ((y + off * cell / 2) // cell + 5).astype(int)
        u, inv = np.unique(k, return_inverse=True); med = np.array([np.median(r[inv == a]) for a in range(len(u))]); r = r - med[inv]
    return np.clip(r, *clip)
def slope(r, T, w=None):
    w = np.ones(len(r)) if w is None else w
    Tm = np.average(T, weights=w); rm = np.average(r, weights=w); t = T - Tm
    s = (w * t * t).sum(); a = -(w * t * (r - rm)).sum() / s
    return a, np.sqrt((w * w * t * t * (r - rm) ** 2).sum()) / s
def corners(sh, x, y, tx, ty, r, w=None):
    """slope a for the lattice on each of the 36 pad corners; [0,0] is the pillar corner"""
    A = np.zeros((6, 6)); E = np.zeros((6, 6))
    for i in range(6):
        for j in range(6): A[i, j], E[i, j] = slope(r, sh(x, y, tx, ty, i * S, j * S), w)
    return A, E
def phase_scan(sh, x, y, tx, ty, r, n=24, w=None, pitch=PITCH):
    g = np.arange(n) * pitch / n; A = np.zeros((n, n)); E = np.zeros((n, n))
    for i in range(n):
        for j in range(n): A[i, j], E[i, j] = slope(r, sh(x, y, tx, ty, g[i], g[j], pitch), w)
    return g, A, E
