#!/usr/bin/env python3
"""imaging_phase.py <window pickles> --kernel ../results/coupling_imaging_kernel.json --out ../results/coupling_imaging_phase.json

The phase of the 0.78 mm term in the mesh-end centroids (the test the coupling report left open on 2026-12-16).

Where do the early-charge centroids pile up within a readout strip? A narrow footprint read by discrete strips pulls the
centroid towards the strip centre (phase 0). Charge pinned to the resistive strips, which lie over the boundaries between
pad columns, pulls it to the boundary (phase 0.5). So the sign of the first harmonic <cos 2 pi phi> tells the two apart:
positive = piled at strip centres, negative = piled at boundaries.

Data: the selection of extra.py (near-normal planes |w| <= 1.2e-3, >= 7 strips, centre strip not at the edge, charge in
t0 - 60 .. t0 + 60 ns over +-2 strips, centre > 150 ADC, no censored sample), centroid of the five strips, phase
phi = (centroid - centre strip position) / 0.78 in [-0.5, 0.5).
Prediction: the same five-strip centroid from the imaging footprints of imaging_kernel.py (near, far, far2 over centre at the
centre's shaped peak, and near2 neglected) for a uniform landing, at the 0.15 mm smear that stands for the data's diffusion.
"""
import argparse
import json
import pickle

import numpy as np

P = 0.78


def data_phases(files):
    out = {'x': [], 'y': []}
    for f in files:
        for p in pickle.load(open(f, 'rb'))['planes']:
            W, pos = p['W'].astype(float), p['pos'].astype(float)
            if abs(p['w']) > 1.2e-3 or len(pos) < 7:
                continue
            ts = np.arange(W.shape[1]) * 60.0
            t0 = float(p['t0'])
            pc = p['p0'] + p['w'] * 30
            c = int(np.argmin(np.abs(pos - pc)))
            if not 2 <= c < len(pos) - 2:
                continue
            k = (ts >= t0 - 60) & (ts <= t0 + 60)
            Q = W[:, k].sum(1)
            s = np.abs(np.arange(len(pos)) - c) <= 2
            q = np.maximum(Q[s], 0)
            if Q[c] <= 150 or q.sum() <= 0 or p['censor'].astype(bool)[s][:, k].any():
                continue
            cen = float(np.sum(q * pos[s]) / q.sum())
            # phase of the centroid relative to the nearest strip centre (the strip grid is regular within a window)
            out[p['view']].append((((cen - pos[c]) / P + 0.5) % 1.0 - 0.5, float(pos[c]), f))
    return {v: np.array([r[:2] for r in a]) for v, a in out.items()}, {v: np.array(['p2' in r[2] for r in a]) for v, a in out.items()}


def harmonic(phi):
    z = np.exp(2j * np.pi * phi)
    m = z.mean()
    n = len(phi)
    return dict(n=n, cos1=float(m.real), sin1=float(m.imag), err=float(np.sqrt(0.5 / n)), rayleigh_Z=float(n * abs(m) ** 2),
                hist=np.histogram(phi, bins=20, range=(-0.5, 0.5))[0].tolist())


def predicted(arm):
    """Centroid of the five strips for a landing at phase phi (uniform), from the imaging footprint of one arm."""
    ph = np.array(arm['phase'])
    near, far, far2 = (np.array(arm[k]) for k in ('near_peak', 'far_peak', 'far2_peak'))
    sg = np.where(ph >= 0, 1, -1)
    cen = sg * (near - far - 2 * far2) / (1 + near + far + far2)      # in pitches, relative to the centre strip
    return harmonic(cen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pickles', nargs='+')
    ap.add_argument('--kernel', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    D, run2 = data_phases(a.pickles)
    res = {'data': {v: harmonic(D[v][:, 0]) for v in 'xy'}, 'predicted': {}, 'by_position': {}, 'by_run': {}}
    for v in 'xy':
        ph, x = D[v][:, 0], D[v][:, 1]
        e = np.quantile(x, np.linspace(0, 1, 7))
        res['by_position'][v] = [dict(lo=float(lo), hi=float(hi), **{k: w for k, w in harmonic(ph[(x >= lo) & (x <= hi)]).items() if k != 'hist'})
                                 for lo, hi in zip(e[:-1], e[1:])]
        res['by_run'][v] = {r: {k: w for k, w in harmonic(ph[run2[v] == (r == 'run2')]).items() if k != 'hist'} for r in ('run1', 'run2')}
        for b in res['by_position'][v]:
            print(f"  {v} strip position {b['lo']:7.1f} .. {b['hi']:7.1f} mm: n {b['n']}  cos {b['cos1']:+.3f}  sin {b['sin1']:+.3f} +- {b['err']:.3f}")
        for r, b in res['by_run'][v].items():
            print(f"  {v} {r}: n {b['n']}  cos {b['cos1']:+.3f}  sin {b['sin1']:+.3f} +- {b['err']:.3f}")
    K = json.load(open(a.kernel))
    for kn, kv in K['kernels'].items():
        for view, arms in kv['views'].items():
            for key, arm in arms.items():
                if isinstance(arm, dict) and 'near_peak' in arm and 'smear0.15' in key:
                    res['predicted'][f'{kn}|{key}'] = predicted(arm)
    for v in 'xy':
        h = res['data'][v]
        print(f"data {v}: n {h['n']}  <cos 2pi phi> {h['cos1']:+.3f} +- {h['err']:.3f}  <sin> {h['sin1']:+.3f}  Z {h['rayleigh_Z']:.0f}")
    for k, h in res['predicted'].items():
        print(f"pred {k}: <cos> {h['cos1']:+.3f}  <sin> {h['sin1']:+.3f}")
    # the offset u (pad centre minus strip centre) that each position bin of X asks for, per arm: the predicted harmonic m(u) at the
    # solved offsets, mirrored (m(-u) = conj m(u), checked at u = +-200), interpolated linearly in the complex plane
    res['u_fit'] = {}
    ug = np.arange(-390, 391, 5.0)
    for arm in ('ions|funnel0', 'ions|funnel1', 'ions_feff02|funnel0', 'ions_feff02|funnel1', 'no_ions|funnel0', 'no_ions|funnel1'):
        pts = {}
        for k, h in res['predicted'].items():
            if f'|x|{arm}|' in k:
                u = float(k.split('_u')[1].split('_')[0])
                pts[u] = complex(h['cos1'], h['sin1'])
                pts[-u] = complex(h['cos1'], -h['sin1'])
        us = np.array(sorted(pts))
        mu = np.interp(ug, us, [pts[u].real for u in us]) + 1j * np.interp(ug, us, [pts[u].imag for u in us])
        rows = []
        for b in res['by_position']['x']:
            md = complex(b['cos1'], b['sin1'])
            i = int(np.argmin(np.abs(mu - md)))
            j = int(np.argmin(np.abs(np.angle(mu * np.conj(md)))))
            rows.append(dict(lo=b['lo'], hi=b['hi'], u_complex=float(ug[i]), dist=float(abs(mu[i] - md)), u_phase=float(ug[j]),
                             amp_ratio=float(abs(md) / abs(mu[j])) if abs(mu[j]) > 0 else None))
        res['u_fit'][arm] = dict(curve_u=ug.tolist(), curve_cos=mu.real.tolist(), curve_sin=mu.imag.tolist(), bins=rows)
        print(arm, ' '.join(f"{r['u_complex']:+.0f}/{r['u_phase']:+.0f}(x{r['amp_ratio']:.2f})" for r in rows))
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
