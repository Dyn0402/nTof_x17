"""may_beat.py -- does strip registration MAKE an asymmetry?  Test on the May board, whose strips (683 um pitch) beat against
the 780 um pads every 7.07 columns.

If the position of a pad column against its resistive strip sets the sharing s1 (cosine) it must also set the asymmetry a1 (sine):
a1 has to repeat at the SAME frequency as s1, 90 degrees out of phase. The frequency is fixed by s1 (strip_beat.py, 0.1414 per
column), so a1 has no free frequency. Its phase is a prediction too. Control: the Y view, and all other frequencies.
"""
import json
import os
import sys
import numpy as np
import survey as S
sys.path.insert(0, str(S.G4 / 'scratchpad/2026-10-20/r5'))
import r5lib as R
rng = np.random.default_rng(5)
NC = 512
k = np.exp(-.5 * (np.arange(-120, 121) / 30.) ** 2)


def cols(view, b='det3 May'):
    c, s, a, run = [], [], [], []
    for r in R.rows():
        if r['build'] != b or r['view'] != view:
            continue
        d = R.L.load(r['f'])
        ok = (d['p'] % 64 >= 4) & (d['p'] % 64 <= 59)
        c.append(S.geo(d['p'][ok])); s.append((d['al'][1] + d['al'][-1])[ok]); a.append((d['al'][-1] - d['al'][1])[ok])
        run.append(np.full(ok.sum(), hash(r['run']) % 1000))
    c, s, a, run = map(np.concatenate, (c, s, a, run))
    m = (np.abs(s) < 3) & (np.abs(a) < 2)
    return c[m], s[m], a[m], run[m]


def colmean(c, y):
    n, q = np.bincount(c, minlength=NC).astype(float), np.bincount(c, y, minlength=NC)
    y = y - (np.convolve(q, k, 'same') / np.maximum(np.convolve(n, k, 'same'), 1e-9))[c]
    m = np.bincount(c, y, minlength=NC) / np.maximum(n, 1)
    w = np.where(n >= 10, n, 0.)
    return m - np.average(m, weights=w), w


def z(m, w, f):
    return 2 * (np.exp(-2j * np.pi * np.outer(np.atleast_1d(f), np.arange(NC))) @ (w * m)) / w.sum()


if __name__ == '__main__':
    out = {}
    F = np.arange(.02, .5, .0005)
    G = np.arange(.134, .152, .00005)
    for b in ('det3 May', 'det3 June-15', 'det2'):
        for v in 'XY':
            c, s, a, run = cols(v, b)
            ms, w = colmean(c, s); ma, _ = colmean(c, a)
            f0 = G[np.abs(z(ms, w, G)).argmax()] if (b, v) != ('det3 June-15', 'Y') else .1414
            if b != 'det3 May' or v == 'Y':
                f0 = .1414
            zs, za = z(ms, w, f0)[0], z(ma, w, f0)[0]
            # errors: bootstrap over events
            bz = []
            for _ in range(300):
                i = rng.integers(0, len(c), len(c))
                x, ww = colmean(c[i], s[i]); y, _ = colmean(c[i], a[i])
                bz.append((z(x, ww, f0)[0], z(y, ww, f0)[0]))
            bz = np.array(bz)
            q = za * np.exp(-1j * np.angle(zs))                    # a1 in the frame of s1: real = in phase, imag = quadrature
            bq = bz[:, 1] * np.exp(-1j * np.angle(bz[:, 0]))
            null = np.abs(z(ma, w, F)); nf = np.array([np.abs(z(ma * rng.choice([-1, 1], NC), w, f0)[0]) for _ in range(2000)])
            o = dict(n=len(c), f=float(f0), s1=float(abs(zs)), a1=float(abs(za)), a1_in_phase=[float(q.real), float(bq.real.std())],
                     a1_quadrature=[float(q.imag), float(bq.imag.std())], p_a1=float((nf >= abs(za)).mean()),
                     rank_among_frequencies=float((null >= abs(za)).mean()))
            out[f'{b}|{v}'] = o
            print(b, v, {kk: (np.round(vv, 4).tolist() if isinstance(vv, (list, float)) else vv) for kk, vv in o.items()})
    json.dump(out, open('results/may_beat.json', 'w'), indent=1)
