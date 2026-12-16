"""model.py -- static model of the X sharing and asymmetry against the offset of the resistive strips.

Charge lands with a Gaussian profile (width sig) around a track position uniform over a pad. A resistive strip (width w, pitch ps)
spreads what it receives evenly over its width. Pad column n sees the charge over its 780 um column, with a blur. Charge over a gap
goes to the nearest strip with probability g, and stays where it lands otherwise. The peak column is the one with the most charge.
harm(): s1 = s0 + As cos(phi), a1 = B sin(phi), phi = 2 pi u / ps, u = position of the pad centre minus that of the
nearest strip centre (u > 0: the strip sits on the low-x side of the pad centre). a1 = (Q+1 - Q-1) / Q0, s1 = (Q+1 + Q-1) / Q0.
NOT modelled: time dependence, shaper, the X/Y checkerboard, the depth mixture of the cloud.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf
P, N = 780., np.arange(-6, 7)
XS = np.linspace(-4200, 4200, 4201)
T = np.linspace(-390, 390, 60, endpoint=False) + 6.5


def pad(x, s):
    return .5 * (erf((x[:, None] - (N - .5) * P) / (s * 2 ** .5)) - erf((x[:, None] - (N + .5) * P) / (s * 2 ** .5)))


def resp(sig, w, ps, u, g, blur=60.):
    """mean s1, a1 for a pad whose centre is u above the nearest strip centre"""
    off = -u
    c = np.round((XS - off) / ps) * ps + off
    S = np.mean([pad(c + v, blur) for v in np.linspace(-w / 2, w / 2, 41)], axis=0)
    D = pad(XS, blur)
    on = (np.abs(XS - c) <= w / 2)[:, None]
    R = np.where(on, S, g * S + (1 - g) * D)
    s, a, n = 0., 0., 0.
    # tracks over +-1.5 pads, keep those whose peak is the central column (n = 0)
    G = np.exp(-.5 * ((XS[None] - np.linspace(-1170, 1170, 181)[:, None]) / sig) ** 2)
    q = (G / G.sum(1, keepdims=True)) @ R
    k = q.argmax(1) == 6
    q = q[k]
    return np.mean((q[:, 5] + q[:, 7]) / q[:, 6]), np.mean((q[:, 7] - q[:, 5]) / q[:, 6])


def harm(sig, w, ps, g, blur=60., nu=16):
    u = (np.arange(nu) + .5) / nu * ps
    sa = np.array([resp(sig, w, ps, x, g, blur) for x in u])
    ph = 2 * np.pi * u / ps
    return sa[:, 0].mean(), 2 * np.mean(sa[:, 0] * np.cos(ph)), 2 * np.mean(sa[:, 1] * np.sin(ph)), sa


def sigma_for(s0, w, ps, g, blur=60.):
    f = lambda x: harm(x, w, ps, g, blur, 6)[0] - s0
    return brentq(f, 120, 1500, xtol=4) if f(120) * f(1500) < 0 else np.nan      # nan: the blur alone shares more than s0


if __name__ == '__main__':
    print('print      g    blur  s0     sig   As      B       B/As')
    for (w, ps, lab, s0s) in ((294, 683, 'May ', (.72,)), (486, 780, 'June', (.5, .72, .95))):
        for s0 in s0s:
            for blur in (60., 200.):
                for g in (0., .5, 1.):
                    sg = sigma_for(s0, w, ps, g, blur)
                    if np.isnan(sg):
                        print(f'{lab} {w}/{ps} {g:.1f}  {blur:4.0f}  {s0:.2f}  not reachable with this blur'); continue
                    m = harm(sg, w, ps, g, blur)
                    print(f'{lab} {w}/{ps} {g:.1f}  {blur:4.0f}  {s0:.2f}  {sg:5.0f}  {m[1]:+.3f}  {m[2]:+.3f}  {m[2]/m[1]:+.2f}')
