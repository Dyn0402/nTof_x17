#!/usr/bin/env python3
"""
make_undershoot_note.py -- the wall baseline undershoot after the flash, against the baseline loop of the SiPM
summing board (MX17_Documentation/sipm_wall/summing_board/README.md).

    python -m ntof_scint_recovery.make_undershoot_note [--out wall-undershoot.html]

Input: the per-run summaries of flash_summary.py (out_dir('summaries')).  The circuit prediction has no fitted
parameter: the measured output up to T0 = 30 us goes into the loop, and after T0 the input is set to zero.
Loop constants: from the SPICE model of the board (AC response of one group, nominal component values).
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from ntof_scint_recovery import quick
from ntof_scint_recovery.common import out_dir

warnings.filterwarnings('ignore')
T_LOOP, T_LP, T_CAP = 341., 60., 2190.       # us: integrator, filter on the PNP base, output capacitor
T0 = 30.
DEPTH_US = (60., 150.)                       # window of the undershoot depth
OFF_RUNS = (224464, 224466)                  # ENABLE gate off, production epoch


def load():
    D = quick.load(out_dir('summaries'))
    cls, run = quick.classify(D), D['run']
    W = [i for i, c in enumerate(D['channels']) if c[0] < 4]
    live = (np.nanmax(D['lin'], axis=2) > quick.LIVE_MV)[:, W]
    te, le = D['t_edges_us'], D['lin_edges_us']
    off = np.isin(run, quick.DIVERT_OFF)
    out = dict(tc=np.sqrt(te[:-1] * te[1:]), lc=.5 * (le[1:] + le[:-1]), n={}, shift={}, lin={})
    for k, s in dict(par=(cls == 'par') & (run >= quick.PRODUCTION_FROM) & ~off,
                     ded=(cls == 'ded') & (run >= quick.PRODUCTION_FROM) & ~off,
                     dedoff=(cls == 'ded') & np.isin(run, OFF_RUNS)).items():
        S, L = D['shift'][s][:, W].astype(float), D['lin'][s][:, W].astype(float)
        S[~live[s]] = np.nan
        L[~live[s]] = np.nan
        out['n'][k], out['shift'][k], out['lin'][k] = int(s.sum()), np.nanmedian(S, axis=0), np.nanmean(L, axis=0)
    return out


def trace(d, k, t, ch=None):
    """Measured output: the mean waveform to 15 us, the baseline after it."""
    y = np.nanmedian(d['shift'][k], axis=0) if ch is None else d['shift'][k][ch]
    l = np.nanmean(d['lin'][k], axis=0) if ch is None else d['lin'][k][ch]
    ok = (d['tc'] < 9e3) & np.isfinite(y)
    return np.where(t < 15, np.interp(t, d['lc'], l), np.interp(t, d['tc'][ok], y[ok]))


def depth_area(d, k, ch=None):
    t = np.arange(-.5, 26, .02)
    td = np.geomspace(*DEPTH_US, 30)
    return -trace(d, k, td, ch).mean(), trace(d, k, t, ch).sum() * .02


def predict(d, k):
    t = np.concatenate([np.arange(-1, 60, .02), np.arange(60, 3100, .5)])
    ym, dt = trace(d, k, t), np.diff(t)
    v = w = c = 0.
    o = np.empty_like(t)
    for i in range(len(t)):
        y = ym[i] if t[i] < T0 else -w - c
        amp = y + c                          # amplifier output, before the output capacitor
        o[i] = y
        if i < len(dt):
            v += amp * dt[i] / T_LOOP
            w += (v - w) * dt[i] / T_LP
            c += y * dt[i] / T_CAP
    return t, o


def pts(x, y):
    return [[round(float(a), 2), round(float(b), 2)] for a, b in zip(x, y)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', type=Path, default=out_dir('undershoot') / 'wall-undershoot.html')
    a = ap.parse_args(argv)
    d = load()
    J, R, rows = {}, [], ''
    tq = (40, 60, 100, 200, 300, 500, 1000)
    for k, nm in (('par', 'Parasitic'), ('ded', 'Dedicated')):
        t, o = predict(d, k)
        g, gp = np.geomspace(15, 2900, 70), np.geomspace(T0 * 1.5, 2900, 60)
        J[k] = dict(meas=pts(g, trace(d, k, g)), circ=pts(gp, np.interp(gp, t, o)))
        for lab, f in (('measured', lambda x: trace(d, k, x)), ('circuit', lambda x: np.interp(x, t, o))):
            rows += f'<tr><td>{nm}, {lab}</td>' + ''.join(f'<td>{v:.1f}</td>' for v in f(np.array(tq, float))) + '</tr>'
        w = np.geomspace(*DEPTH_US, 30)
        print(k, d['n'][k], 'nominal-circuit depth/area', -1e3 * np.interp(w, t, o).mean() / depth_area(d, k)[1],
              'measured', 1e3 * depth_area(d, k)[0] / depth_area(d, k)[1])
    J['chan'] = {}
    for k in ('par', 'ded', 'dedoff'):
        q = np.array([depth_area(d, k, c) for c in range(32)])
        R.append(1e3 * q[:, 0] / q[:, 1])
        J['chan'][k] = [[round(float(x)), round(float(y), 1), f'wall {"ABCD"[i // 8]}, channel {i % 8 + 1}']
                        for i, (y, x) in enumerate(q)]
    R = np.concatenate(R)
    print('depth/area, 96 points: median %.2f, 2.5-97.5%% %.2f-%.2f mV per 1000 mV us' % (np.median(R), *np.percentile(R, [2.5, 97.5])))
    J['slope'] = float(np.median(R))
    html = (Path(__file__).with_name('undershoot_note.html').read_text()
            .replace('/*DATA*/', json.dumps(J, separators=(',', ':'))).replace('<!--ROWS-->', rows)
            .replace('<!--TQ-->', ''.join(f'<th>{x} µs</th>' if x < 1000 else '<th>1 ms</th>' for x in tq)))
    a.out.write_text(html)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
