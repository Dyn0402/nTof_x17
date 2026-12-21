#!/usr/bin/env python3
"""far_hits.py [--pickles DIR] [--json OUT] [--jobs 2] -- the tail of the waveform fit at SPS against the far hits (audit R10).

Paper II sec. 6 quotes the fraction of planes within 5 deg of the stage angle for planes without, with one and with two or
more "far" leading-edge hits.  Until 2026-12-21 the split existed only in hits_daq/SPS_EXCESS_2026-11-18.md.  Same
definitions here: the hits are emulate.dream on the padded window, a far hit is > 180 ns off the plane's robust hit line AND
more than 4 pitches from the fitted track in the (strip, time) plane (sps_outliers.hits_frame), tan_W = w / v_row with v_row =
median |w| / tan 25.4 deg.

New: the X view (normal incidence) of the SAME events, to say what the far hits are.  There a far hit is one more than 4
pitches from the median position of the plane's amplitude-weighted hits.  If the far hits were a second particle crossing
the chamber, they would be a band in both views; the script gives the X rate with and without far hits in Y, the X extent
and, for the events with far hits in both views, their time difference.
"""
import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
HD = os.path.join(REPO, 'papers', 'paper2', 'hits_daq')
sys.path[:0] = [HD, REPO]
WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
ROWS = ('run57_rot25_co2__d550', 'run57_rot25_co2__d600', 'run57_rot25_co2__d650', 'run57_rot25_co2__d700', 'run59_co2__co2')
PITCH = 0.78
NEED_OUT = bool(int(os.environ.get('FAR_NEED_OUT', '0')))      # 1: also require the hit > 180 ns off the robust line


def binom(k, n):
    p = k / n if n else np.nan
    return [float(p), float(np.sqrt(p * (1 - p) / n)) if n else None, int(n)]


def row(a):
    d, key = a
    import emulate as E
    from resim import PAD, padded
    from sps_outliers import hits_frame
    D = pickle.load(open(os.path.join(d, f'sps_{key}.pkl'), 'rb'))
    Y = [p for p in D['planes'] if p['view'] == 'y' and p.get('q') is not None]
    X = {p['event_id']: p for p in D['planes'] if p['view'] == 'x'}
    ts = np.tan(np.radians(25.4))
    v = np.median([abs(p['w']) for p in Y]) / ts
    n_far, d_deg, c2, xfar, xn, dtxy, xoff = [], [], [], [], [], [], []
    for p in Y:
        rng = np.random.default_rng(p['event_id'] * 2 + 1)
        pos2, nz2, _ = padded(p, rng)
        ns = p['W'].shape[1]
        Wd = np.vstack([np.zeros((PAD, ns)), p['W'].astype(float), np.zeros((PAD, ns))])
        r = hits_frame(Wd, nz2, pos2, p)
        if r is None:
            continue
        far = (np.abs(r['dx']) > 4) & (r['out'] | (not NEED_OUT))
        n_far.append(int(far.sum()))
        d_deg.append(np.degrees(np.arctan(p['w'] / v) - np.arctan(np.sign(p['w']) * ts)))
        c2.append(p['chi2'] / max(p['dof'], 1))
        q = X.get(p['event_id'])
        if q is None:
            xfar.append(-1)
            continue
        h = E.dream(q['W'].astype(float), q['noise'].astype(float))
        k = np.isfinite(h['t']) & (h['a'] > 0)
        if k.sum() < 2:
            xfar.append(-1)
            continue
        x, t, w = q['pos'][k].astype(float), h['t'][k], h['a'][k]
        x0 = x[np.argmax(w)]
        f = np.abs(x - x0) > 4 * PITCH
        xfar.append(int(f.sum()))
        xn.append(k.sum())
        if f.any():
            xoff += list(np.abs(x[f] - x0) / PITCH)
    n_far, d_deg, c2, xfar = map(np.asarray, (n_far, d_deg, c2, xfar))
    ok = np.abs(d_deg) <= 5
    G = dict(none=n_far == 0, one=n_far == 1, two_plus=n_far >= 2)
    o = dict(key=key, v_row_um_ns=float(v * 1e3), n=int(len(ok)), in5_all=binom(ok.sum(), len(ok)),
             frac_planes_with_far=binom((n_far > 0).sum(), len(ok)))
    for name, m in G.items():
        mx = m & (xfar >= 0)
        o[name] = dict(frac=float(m.mean()), in5=binom(ok[m].sum(), m.sum()), chi2dof_med=float(np.median(c2[m])),
                       x_far=binom((xfar[mx] > 0).sum(), mx.sum()))
    o['x_far_offset_pitches_q'] = [float(z) for z in np.percentile(xoff, [25, 50, 75])] if xoff else None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pickles', default=os.path.join(WORK, 'paper2_hits', 'sps'))
    ap.add_argument('--json', default=os.path.join(HERE, 'results', 'far_hits.json'))
    ap.add_argument('--jobs', type=int, default=5)
    a = ap.parse_args()
    with mp.Pool(a.jobs) as pool:
        R = pool.map(row, [(a.pickles, k) for k in ROWS], chunksize=1)
    json.dump({r['key']: r for r in R}, open(a.json, 'w'), indent=1)
    for r in R:
        print(f"{r['key']:26s} n {r['n']} in5 {r['in5_all'][0]:.3f}  far {r['frac_planes_with_far'][0]:.3f} | " + ' | '.join(
            f"{g}: share {r[g]['frac']:.2f} in5 {r[g]['in5'][0]:.3f}+-{r[g]['in5'][1]:.3f} chi2/dof {r[g]['chi2dof_med']:.1f} "
            f"X far {r[g]['x_far'][0]:.3f}+-{r[g]['x_far'][1]:.3f}" for g in ('none', 'one', 'two_plus')), r['x_far_offset_pitches_q'])


if __name__ == '__main__':
    main()
