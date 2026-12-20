"""Triangular pillar lattice: distances, shadow fraction, radial profiles.  Parameters from hexfit.py (hex_<chamber>.json)."""
import json, numpy as np
from scipy.stats import ncx2
W = '/media/ucla/work/pillars/'
class Lat:
    def __init__(s, ch):
        o = json.load(open(f'{W}hex_{ch}.json')); s.p = o['p']; s.x0, s.y0 = o['x0'], o['y0']; s.o = o
        import hexfit as HF; s.G = HF.recip(*s.p[:3]); s.A = np.linalg.inv(s.G).T            # rows: lattice vectors
        s.a = s.p[0]; s.area = abs(np.linalg.det(s.A)); s.off = np.zeros(2)
    def dist(s, x, y):
        u = np.c_[np.ravel(x) - s.x0 - s.p[3] - s.off[0], np.ravel(y) - s.y0 - s.p[4] - s.off[1]]; n = u @ s.G.T; f = n - np.floor(n); d = np.full(len(u), 99.)
        for i in (0, 1):
            for j in (0, 1): q = (f - [i, j]) @ s.A; d = np.minimum(d, np.hypot(q[:, 0], q[:, 1]))
        return d
class Shade:
    """T = mean over depth of P(land within R of a pillar); Gaussian of variance s_pos^2 + D2 z"""
    def __init__(s, lat, R, D2, gap, spos, nz=12):
        s.lat = lat; s.z = (np.arange(nz) + .5) * gap / nz; s.d = np.linspace(0, 2.7, 109); s.t = [ncx2.cdf(R * R / (spos ** 2 + D2 * z), 2, s.d ** 2 / (spos ** 2 + D2 * z)) for z in s.z]
    def __call__(s, x, y, tx, ty): return sum(np.interp(s.lat.dist(x + tx * z, y + ty * z), s.d, t) for z, t in zip(s.z, s.t)) / len(s.z)
