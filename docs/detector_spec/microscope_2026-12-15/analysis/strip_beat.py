#!/usr/bin/env python3
"""The resistive-strip pitch of a chamber from its own cosmic data: the beat of the strips against the 780 um pads.

Strips on a pitch p under pads on 780 um shift by (780 - p) per pad column, so every quantity that depends on the
position of a column against its strip repeats with frequency f = 780/p - 1 per column: 0.142 (7.0 columns) for the
683 um pitch of the M-Cube MultiGen v4 screen, and no beat at all for a 780 um print. The quantity used is the share of
the X-view charge on the two neighbouring strips (s1, per event, in phase with the central strip), averaged per column
and detrended (30 columns). Only the X view runs across the resistive strips, so the Y view is the control.

Data: the raw survey of the October X-asymmetry study (MX17_Geant/scratchpad/2026-10-20/r5/r5lib.py).
Trap: 9/64 = 0.1406, a harmonic of the 64-channel chips, cannot be told from 0.142 by frequency alone. The other chip
harmonics and the Y view are printed for that reason.

Usage: NB_RAW=~/x17/nb_asym_raw strip_beat.py <output folder>     -> strip_beat.json, strip_beat.png
"""
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
OUT = Path(sys.argv[1]).resolve()
os.environ.setdefault('NB_RAW', os.path.expanduser('~/x17/nb_asym_raw'))
R5 = Path(os.environ.get('MX17_GEANT', os.path.expanduser('~/CLionProjects/MX17_Geant'))) / 'scratchpad/2026-10-20/r5'
sys.path.insert(0, str(R5))
import r5lib as R  # noqa: E402

PAD, NC = 780., 512
F = np.arange(0.02, 0.5, 0.00025)
BAND = (F >= 0.134) & (F <= 0.152)               # 677-688 um, fixed before looking: 683 (M-Cube) and 680 +- 3 (photos)
rng = np.random.default_rng(3)
E = np.exp(-2j * np.pi * np.outer(F, np.arange(NC)))
NAME = {'det3 May': 'May board (bulked 5 May)', 'det3 June-15': 'chamber A', 'det2': 'chamber B', 'det6': 'chamber C',
        'det7': 'chamber D', 'det4': 'chamber E', 'det1': 'det1 (not in the paper)'}


def load(b, view):
    p, s = [], []
    for r in R.rows():
        if r['build'] != b or r['view'] != view:
            continue
        d = R.L.load(r['f'])
        ok = (d['p'] % 64 >= 4) & (d['p'] % 64 <= 59)
        p.append(d['p'][ok] % NC)
        s.append((d['al'][1] + d['al'][-1])[ok])
    p, s = np.concatenate(p), np.concatenate(s)
    c = 64 * (p // 64) + 63 - p % 64
    m = np.abs(s) < 3
    c, s = c[m], s[m]
    n, q = np.bincount(c, minlength=NC).astype(float), np.bincount(c, s, minlength=NC)
    k = np.exp(-.5 * (np.arange(-120, 121) / 30.) ** 2)
    s = s - (np.convolve(q, k, 'same') / np.maximum(np.convolve(n, k, 'same'), 1e-9))[c]
    cm = np.bincount(c, s, minlength=NC) / np.maximum(n, 1)
    w = np.where(n >= 10, n, 0.)
    return len(c), np.where(w > 0, cm - np.average(cm, weights=w), 0.), w


def amp(cm, w, e=E):
    return 2 * np.abs(e @ (w * cm)) / w.sum()


res = {}
for b in NAME:
    for view in 'XY':
        n, cm, w = load(b, view)
        a = amp(cm, w)
        i = int(np.argmax(np.where(BAND, a, 0)))
        flips = [cm * rng.choice([-1, 1], NC) for _ in range(1000)]
        null = np.array([amp(x, w, E[BAND]).max() for x in flips])
        # inject the amplitude of the May board at a random phase: how often would this data set show more than it does?
        inj = np.array([amp(x + .0887 * np.cos(2 * np.pi * (.1414 * np.arange(NC) + rng.random())), w, E[BAND]).max()
                        for x in flips])
        res[f'{b}|{view}'] = q = dict(
            n=n, columns=int((w > 0).sum()), amp=float(a[i]), f=float(F[i]), pitch=float(PAD / (1 + F[i])),
            p=float(np.mean(null >= a[i])), null95=float(np.percentile(null, 95)),
            p_below_if_May_like=float(np.mean(inj <= a[i])),
            chip={k: round(float(amp(cm, w, np.exp(-2j * np.pi * k / 64 * np.arange(NC))[None])[0]), 4) for k in range(2, 17)},
            spectrum=a.tolist())
        print(f"{b:13s} {view} n {n:6d} cols {q['columns']:3d}: max {q['amp']:.4f} at f {q['f']:.4f} ({q['pitch']:.0f} um), "
              f"p {q['p']:.3f}, null95 {q['null95']:.4f}; P(<= this | May-like beat) {q['p_below_if_May_like']:.3f}", flush=True)

# frequency error on the May board: inject the fitted wave on sign-flipped residuals and refit
n, cm, w = load('det3 May', 'X')
G = np.arange(.134, .152, .00005)
EG = np.exp(-2j * np.pi * np.outer(G, np.arange(NC)))
z = EG @ (w * cm)
f0 = G[np.abs(z).argmax()]
z0 = 2 * z[np.abs(z).argmax()] / w.sum()
wave = np.abs(z0) * np.cos(2 * np.pi * f0 * np.arange(NC) + np.angle(z0))
ff = np.array([G[amp(wave + (cm - wave) * rng.choice([-1, 1], NC), w, EG).argmax()] for _ in range(1000)])
res['May pitch'] = dict(f=float(f0), f_err=float(ff.std()), pitch=float(PAD / (1 + f0)), pitch_err=float((PAD / (1 + ff)).std()))
print('May board:', res['May pitch'], 'chip harmonics', res['det3 May|X']['chip'])
json.dump(res, open(OUT / 'strip_beat.json', 'w'))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, constrained_layout=True)
for ax, b in zip(axs, ('det3 May', 'det3 June-15')):
    for v, c, lw in (('Y', '#9aa5b1', 1.), ('X', '#0b3d91', 1.4)):
        ax.plot(F, res[f'{b}|{v}']['spectrum'], color=c, lw=lw, label=f'{v} view' + (' (control)' if v == 'Y' else ''))
    ax.axvline(PAD / 683 - 1, color='#D55E00', lw=1, ls='--', label='expected for 683 µm strips')
    ax.set(xlabel='frequency (1 / pad column)', xlim=(.1, .2), title=NAME[b])
    ax.spines[['top', 'right']].set_visible(False)
axs[0].set_ylabel('modulation of the charge share\nof the neighboring strips')
axs[0].legend(frameon=False, fontsize=8)
axs[0].set_ylim(0, .1)
fig.savefig(OUT / 'strip_beat.png', dpi=160)
