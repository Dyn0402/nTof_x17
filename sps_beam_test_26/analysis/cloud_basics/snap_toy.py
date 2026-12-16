#!/usr/bin/env python3
"""snap_toy.py -- how much would snapping to the resistive strips move the 0.78 mm harmonic of the X centroid?

Companion of snap_test.py (same estimator, same phase convention: theta = 2 pi x / 0.78 mm, 0 = pad column centre,
180 deg = pad-column boundary = centre of a resistive strip placed with its gaps over the pad centres).

Toy event: a head-on track (|tan| < 0.05, centroid uniform over one pitch) through a 30 mm gap; 150 electrons uniform in
depth z, transverse diffusion sigma = D sqrt(z / 1 cm), exponential avalanche gains. Snapping: an electron that lands on a
resistive strip (486 um wide, centred on the pad-column boundary) has its charge spread evenly over the strip width with
probability g; with ggap = 1 an electron landing in a gap also goes to the nearest strip with probability g. Charge is
integrated on 0.78 mm columns with an 80 um induction blur, then a discrete neighbour kernel (c1 on +-1, 0.1 c1 on +-2)
stands in for the readout sharing that makes the measured X profile (peak 0.45, +-1 0.23, +-2 0.05 of the 5-strip sum).
D = 0.20 mm/sqrt(cm) with c1 = 0.30 matches det3's X profile and its w5 / w7 harmonics (0.08 / 0.03).
Also the 7-strip harmonic of the narrowest third of events by peak fraction (the cut itself favours clouds centred on a
strip, so it is only compared with the same cut on the data). Not modelled: time dependence, the X/Y checkerboard, the +-1 asymmetry, noise (noise / charge < 0.1 % here).

    snap_toy.py        -> results/snap_toy.json        (~15 min single core; < 1 GB)
    snap_toy.py gain   -> results/snap_toy_gain.json   (det3-like cloud with a lognormal strip gain spread of 0.2 and 0.4)
    snap_toy.py map    -> results/snap_toy_map.json    (strip offset random per event; P of the registration-map regression)
"""
import json
import os

import numpy as np
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
P, W, GAP, NE, BLUR = 0.78, 0.486, 30., 150, 0.08
COLS = np.arange(-12, 13)
rng = np.random.default_rng(1)


def pads(x, q):
    lo, hi = (COLS - .5) * P, (COLS + .5) * P
    s = BLUR * 2 ** .5
    f = .5 * (erf((hi - x[..., None]) / s) - erf((lo - x[..., None]) / s))
    return (f * q[..., None]).sum(1)


def sim(nev, D, g, ggap, rphase=False):
    """rphase: the strip offset is random per event (as over a board whose registration drifts); returns it too"""
    s0 = rng.uniform(0, P, (nev, 1)) if rphase else np.full((nev, 1), P / 2)
    x0 = rng.uniform(-P / 2, P / 2, nev)
    tan = rng.uniform(-.05, .05, nev)
    z = rng.uniform(0, GAP, (nev, NE))
    x = x0[:, None] + tan[:, None] * (z - GAP / 2) + rng.normal(0, 1, (nev, NE)) * D * np.sqrt(z / 10.)
    q = rng.exponential(1., (nev, NE))
    c = np.round((x - s0) / P) * P + s0                       # nearest resistive-strip centre (nominal: pad-column boundary)
    on = np.abs(x - c) <= W / 2
    snap = on & (rng.random(x.shape) < g)
    if ggap:
        snap |= ~on & (rng.random(x.shape) < g)
    Q = pads(x, np.where(snap, 0., q))
    for v in np.linspace(-W / 2, W / 2, 9):
        Q = Q + pads(c + v, np.where(snap, q / 9, 0.))
    return (Q, s0[:, 0]) if rphase else Q


def kern(Q, c1):
    K = Q.copy()
    for d, c in ((1, c1), (2, .1 * c1)):
        K[:, d:] += c * Q[:, :-d]; K[:, :-d] += c * Q[:, d:]
    return K


def est(Q, h):
    n = len(Q); k = Q.argmax(1); idx = np.clip(k[:, None] + np.arange(-h, h + 1), 0, Q.shape[1] - 1)
    qq = np.clip(Q[np.arange(n)[:, None], idx], 0, None)
    return (COLS[idx] * P * qq).sum(1) / qq.sum(1), Q[np.arange(n), k] / qq.sum(1)


def run_map(D, c1, g, ggap, gs=0., nch=6, n=3000):
    """the registration-map test of snap_test.py: strip offset random per event, regress z = D + P exp(i theta_strip)"""
    cs, th, pf = [], [], []
    for _ in range(nch):
        Q, s0 = sim(n, D, g, ggap, rphase=True)
        K = kern(Q, c1)
        if gs:
            K = K * np.exp(rng.normal(0, gs, K.shape))
        cs.append(est(K, 3)[0]); pf.append(est(K, 2)[1]); th.append(2 * np.pi * s0 / P)
    c, th, pf = map(np.concatenate, (cs, th, pf))
    top = pf >= np.quantile(pf, 2 / 3)
    out = dict(D=D, c1=c1, g=g, ggap=ggap, gain_spread=gs, n=len(c))
    for lab, k in (('all', np.ones(len(c), bool)), ('top3', top)):
        z = np.exp(2j * np.pi * c[k] / P)
        X = np.c_[np.ones(k.sum()), np.exp(1j * th[k])]
        b = np.linalg.lstsq(X, z, rcond=None)[0]
        out[f'w7_{lab}_D'] = [float(b[0].real), float(b[0].imag)]
        out[f'w7_{lab}_P'] = [float(b[1].real), float(b[1].imag)]
    print(f"map toy D {D} g {g} ggap {ggap} gs {gs}: all D {out['w7_all_D'][0]:+.3f} P {out['w7_all_P'][0]:+.3f}{out['w7_all_P'][1]:+.3f}i"
          f"  narrow third D {out['w7_top3_D'][0]:+.3f} P {out['w7_top3_P'][0]:+.3f}{out['w7_top3_P'][1]:+.3f}i", flush=True)
    return out


def run(D, c1, g, ggap, gs=0., nch=6, n=3000):
    cs = {h: [] for h in (1, 2, 3)}; pf = []
    for _ in range(nch):
        K = kern(sim(n, D, g, ggap), c1)
        if gs:                                                 # strip-to-strip gain spread (lognormal)
            K = K * np.exp(rng.normal(0, gs, K.shape))
        for h in cs:
            c, f = est(K, h); cs[h].append(c)
            if h == 2:
                pf.append(f)
    out = dict(D=D, c1=c1, g=g, ggap=ggap, gain_spread=gs, n=nch * n, peak_fraction_w5=float(np.median(np.concatenate(pf))),
               stat_err=float(1 / (2 * nch * n) ** .5))
    pf = np.concatenate(pf); top = pf >= np.quantile(pf, 2 / 3)
    for h in cs:
        c = np.concatenate(cs[h])
        for m in (1, 2):
            Z = np.exp(2j * np.pi * m * c / P).mean()
            out[f'w{2 * h + 1}_Z{m}'] = [float(Z.real), float(Z.imag)]
        Z = np.exp(2j * np.pi * c[top] / P).mean()             # narrowest third by peak fraction (selection-biased:
        out[f'w{2 * h + 1}_Z1_top3'] = [float(Z.real), float(Z.imag)]   # compare only with the same cut on the data)
    print(f"D {D} c1 {c1} g {g} ggap {ggap} gs {gs}: pf5 {out['peak_fraction_w5']:.3f}  " +
          '  '.join(f"w{2 * h + 1} Z1 {out[f'w{2 * h + 1}_Z1'][0]:+.3f}{out[f'w{2 * h + 1}_Z1'][1]:+.3f}i" for h in cs) +
          f"  narrow third w7 {out['w7_Z1_top3'][0]:+.3f}", flush=True)
    return out


def main():
    import sys
    if sys.argv[1:] == ['map']:                                # the registration-map regression, calibrated
        cfg = [(.20, .30, g, gg, gs) for gs in (0., .2) for g, gg in ((0, 0), (1, 0), (1, 1))]
        json.dump([run_map(*c) for c in cfg], open(os.path.join(HERE, 'results', 'snap_toy_map.json'), 'w'), indent=1)
        return
    if sys.argv[1:] == ['gain']:                               # strip gain spread: does it dilute the narrow-third cut?
        cfg = [(.20, .30, g, gg, gs) for gs in (.2, .4) for g, gg in ((0, 0), (1, 1))]
        json.dump([run(*c) for c in cfg], open(os.path.join(HERE, 'results', 'snap_toy_gain.json'), 'w'), indent=1)
        return
    cfg = [(D, .30, g, gg) for D in (.15, .20, .25) for g, gg in ((0, 0), (.5, 0), (1, 0), (1, 1))]
    cfg += [(.30, 0., 0, 0)]                                   # wide cloud, no kernel: the w5 DNL turns to 180 deg
    json.dump([run(*c) for c in cfg], open(os.path.join(HERE, 'results', 'snap_toy.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
