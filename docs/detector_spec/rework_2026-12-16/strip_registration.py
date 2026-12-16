#!/usr/bin/env python3
"""Can 486 um resistive strips on the 780 um pad pitch make the X sharing and asymmetry modulation seen on the June boards?

A one-dimensional, static model. Charge lands with a Gaussian profile (width sig) around a track position that is uniform
over a pad. A resistive strip spreads the charge it receives evenly over its width. X strip n sees the charge over its
780 um column (60 um blur). Charge that arrives over a gap either stays where it lands ('stay') or goes to the nearest
resistive strip ('nearest'). The print offset is scanned over one pitch.

sig is set from the mean sharing f0 of each chamber, so the two modulation amplitudes are predictions. They are compared with
the one-phase fit of 2026-11-30 (rerun/paper1_gap/sharing/results/results.json): f1 = f0 + A cos(phi), a_Q = a0 + B sin(phi).
NOT modelled: the time dependence, the shaper, the checkerboard of X and Y pads, the spread of sig over the drift gap.

Usage: .venv/bin/python docs/detector_spec/rework_2026-12-16/strip_registration.py
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

P, N = 780., np.arange(-6, 7)
XS = np.linspace(-4000, 4000, 4001)
OFF = np.arange(0, 780, 30.)
RES = Path(__file__).resolve().parents[3] / 'rerun/paper1_gap/sharing/results/results.json'


def direct(x, s=60.):
    return .5 * (erf((x[:, None] - (N - .5) * P) / (s * 2 ** .5)) - erf((x[:, None] - (N + .5) * P) / (s * 2 ** .5)))


def model(sig, w, off, gap):
    c = np.round((XS - off) / P) * P + off                       # centre of the nearest resistive strip
    S = np.mean([direct(c + u) for u in np.linspace(-w / 2, w / 2, 61)], axis=0)
    R = np.where((np.abs(XS - c) <= w / 2)[:, None], S, direct(XS)) if gap == 'stay' else S
    f, a = [], []
    for t in np.linspace(-390, 390, 79, endpoint=False):
        g = np.exp(-.5 * ((XS - t) / sig) ** 2)
        q = (g / g.sum()) @ R
        i = q.argmax()
        f.append((q[i - 1] + q[i + 1]) / q[i])
        a.append((q[i - 1] - q[i + 1]) / (q[i - 1] + q[i + 1]))
    return np.mean(f), np.mean(a)


d = json.load(open(RES))
fits = {'A': d['phase'], 'E': d['phase_other']['E'], 'B': d['phase_other']['B']}
for ch, o in fits.items():
    p = o['par']
    print(f"{ch}: measured mean f1 {p['f0'][0]:.3f}, amplitude f1 {abs(p['A'][0]):.3f} +- {p['A'][1]:.3f}, a_Q {abs(p['B'][0]):.3f} +- "
          f"{p['B'][1]:.3f}; period {o['period_mm']:.0f} mm; the offset changes by {780 * 4 * p['a'][0] / 2 / np.pi:+.0f} um over 400 mm in x, "
          f"{780 * 4 * p['b'][0] / 2 / np.pi:+.0f} um in y")
    for gap in ('stay', 'nearest'):
        s = brentq(lambda s: np.mean([model(s, 486., x, gap)[0] for x in OFF[::3]]) - p['f0'][0], 150, 1200, xtol=3)
        F, ph = np.array([model(s, 486., x, gap) for x in OFF]), 2 * np.pi * OFF / P
        print(f"   486/780, gap charge '{gap}': sigma {s:.0f} um, amplitude f1 {abs(2 * np.mean(F[:, 0] * np.cos(ph))):.3f}, "
              f"a_Q {abs(2 * np.mean(F[:, 1] * np.sin(ph))):.3f}")
