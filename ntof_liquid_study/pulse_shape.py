#!/usr/bin/env python3
"""
pulse_shape.py -- the mean shape of a muon-sized liquid pulse, data against the model.

The shape of a scintillation pulse holds two things: the decay of the scintillator and the
spread of the photon path lengths inside the cell.  A cell whose walls reflect well sends
many photons on long paths with many bounces, and the pulse gets wider; a dark cell keeps
only the direct light.  So the shape tests the reflector independently of the light yield,
and independently of the single-photoelectron calibration.

Data: the peak-aligned mean of pulses of 20-60 mV (`mean_small` of data/spe_tail.py), per cell.
Model: the photoelectron arrival times of a scan_ntof.py run, pooled over the muons on the
PMT side of the cell (cell y > --ymin).  We synthesise pulses as the data record them: N
photoelectrons, each the measured mean single-photoelectron pulse with a 50 % charge spread,
a 1 ns transit-time jitter, 1 ns sampling with a random phase and 0.57 mV of noise.  We keep
those of 20-60 mV, align them at the peak sample and average, as for the data.
References: the scintillator alone (no transport), for three fast decay times.

    python -m ntof_liquid_study.pulse_shape <scan dir> <config> [...] --arm A
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from ntof_liquid_study.ampmodel import NOISE_MV, SPE_REL_SIGMA, SPE_T, TTS_NS, event_times, spe_shape

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study'
SPE_NPZ = WORK / 'spe' / 'all_t13' / 'spe_tail.npz'
T_DATA = np.arange(-100, 500)          # sample index of mean_small relative to the peak
WIN = (-10, 150)                       # compared window, ns


def pooled_times(path: Path, ymin: float) -> np.ndarray:
    return np.concatenate(event_times(path, ymin, 1e9))


def scint_only(t1: float, f1: float, rng, n=300000, t2=35.0, t3=270.0, rise=0.7) -> np.ndarray:
    """photon emission times of the scintillator alone: fast t1 (fraction f1), the rest 85/15 in t2/t3"""
    u = rng.random(n)
    tau = np.where(u < f1, t1, np.where(u < f1 + (1 - f1) * 0.85, t2, t3))
    return rng.exponential(tau) + rng.exponential(rise, n)


def synth(pool: np.ndarray, spe: np.ndarray, rng, n_range=(6, 40), n_ev=3000, amp_win=(20.0, 60.0)):
    """peak-aligned mean of synthetic pulses of 20-60 mV, normalised to the peak, on T_DATA"""
    grid = np.arange(-150, 560)
    acc = np.zeros(len(T_DATA))
    k = 0
    batch = 400
    while k < n_ev:
        n = rng.integers(n_range[0], n_range[1] + 1)
        t = rng.choice(pool, (batch, n)) + rng.normal(0, TTS_NS, (batch, n))
        t = t - np.median(t, axis=1, keepdims=True)
        q = np.clip(1 + SPE_REL_SIGMA * rng.standard_normal((batch, n)), 0.05, None)
        g = grid[None, :] + rng.random((batch, 1))
        w = np.zeros((batch, len(grid)))
        for j in range(n):
            w += q[:, j:j + 1] * np.interp(g - t[:, j:j + 1], SPE_T, spe, left=0, right=0)
        w += rng.normal(0, NOISE_MV, w.shape)
        kp = w.argmax(axis=1)
        a = w[np.arange(batch), kp]
        ok = (a > amp_win[0]) & (a < amp_win[1]) & (kp >= 100) & (kp + 500 <= len(grid))
        for i in np.where(ok)[0]:
            acc += w[i, kp[i] - 100:kp[i] + 500] / a[i]
            k += 1
    return acc / k, k


def metrics(w: np.ndarray) -> dict:
    t = T_DATA
    hm = np.where(w > 0.5)[0]
    base = (t > -10) & (t < 150)
    tot = w[base].sum()
    return dict(fwhm=int(hm[-1] - hm[0] + 1) if len(hm) else 0, area_over_peak=float(tot),
                f_10_30=float(w[(t >= 10) & (t < 30)].sum() / tot),
                f_30_60=float(w[(t >= 30) & (t < 60)].sum() / tot),
                f_60_150=float(w[(t >= 60) & (t < 150)].sum() / tot),
                w_4=float(w[t == 4][0]), w_8=float(w[t == 8][0]), w_12=float(w[t == 12][0]),
                w_25=float(w[t == 25][0]), w_60=float(w[t == 60][0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scan')
    ap.add_argument('configs', nargs='*')
    ap.add_argument('--arm', default='A')
    ap.add_argument('--ymin', type=float, default=0.0, help='cell y (cm) above which muons are pooled')
    ap.add_argument('--out', default=str(WORK / 'pulse'))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    small = np.load(SPE_NPZ)[f'LIQ{args.arm}_mean_small']
    spe = spe_shape(args.arm)
    sel = (T_DATA >= WIN[0]) & (T_DATA < WIN[1])
    res = {'data': metrics(small)}
    store = {'t': T_DATA, 'data': small}
    pools = {f'scint only, fast {t1:g} ns': scint_only(t1, f1, rng) for t1, f1 in ((2.5, 0.85), (3.5, 0.82), (4.4, 0.80))}
    for c in args.configs:
        pools[c] = pooled_times(Path(args.scan) / f'{c}.root', args.ymin)
    for name, pool in pools.items():
        w, k = synth(pool, spe, rng)
        m = metrics(w)
        m['rms_diff'] = float(np.sqrt(np.mean((w[sel] - small[sel]) ** 2)))
        m['n_synth'] = k
        res[name] = m
        store[name] = w
        print(f'{name:28s}', json.dumps({kk: round(v, 4) if isinstance(v, float) else v for kk, v in m.items()}),
              flush=True)
    print(f'{"data":28s}', json.dumps({kk: round(v, 4) if isinstance(v, float) else v for kk, v in res['data'].items()}))
    (out / f'pulse_{args.arm}.json').write_text(json.dumps(res, indent=1))
    np.savez(out / f'pulse_{args.arm}.npz', **store)


if __name__ == '__main__':
    main()
