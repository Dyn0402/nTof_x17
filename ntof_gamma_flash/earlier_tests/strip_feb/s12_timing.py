#!/usr/bin/env python
"""s12_timing.py -- absolute and cable-free timing of the strip flash in runs 223009+223011.

Time zero is the PKUP peak of each bunch. The scintillator reference is WALL2 (card 5 ch 1, the only
scintillator channel of these runs whose flash edge is sharp and early; WALL5-8 come ~700 ns later and
are cabled differently). For the strips (MGAS1, MGAS4) we give
  t_mean_onset   onset of the mean pulse (3 sigma, as in July), which is the start of the every-bunch part,
  t_V10, t_V50   the times at which the Poisson variance V(t) (deposits only) reaches 10 % and 50 % of its
                 maximum within 1 us of the onset,
  bulk_half      the time at which the mean, after the every-bunch floor is removed, reaches 50 % of its
                 early plateau (maximum of a 50-ns boxcar in the 500 ns after its own onset).
Bootstrap over bunches (200 resamples) gives the statistical error of t_V10/t_V50.
Writes results/timing.json."""
import sys, os, json, numpy as np
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RES, load_ext
from s07_raw_flash import load_aligned, WIN, CLASSES, mean_var
from s09_shape import onset


def v_times(v, i0):
    vv = uniform_filter1d(np.clip(v, 0, None), 10)
    mx = vv[i0:i0 + 1000].max()
    return int(np.where(vv[i0 - 100:] > 0.1 * mx)[0][0]) + i0 - 100, int(np.where(vv[i0 - 100:] > 0.5 * mx)[0][0]) + i0 - 100


def main():
    out = {}
    # WALL2 edge
    edges = []
    for run in (223009, 223011):
        d = load_ext(run)
        keep = (d['pk_amp'] > 22000) & (np.abs(d['pk_t'] - 13342) < 15)
        x = d['WALL2'][keep].astype(float); b = np.median(x[:, :800], 1); y = x - b[:, None]
        sh = np.round(d['pk_t'][keep] - 13342).astype(int)
        al = np.array([np.roll(y[k], -sh[k]) for k in range(len(y))])
        m = al.mean(0); t = np.arange(10500, 13500) - 13342
        pmax = m.max()
        for f in (0.02, 0.1, 0.5):
            edges.append((run, f, float(t[np.where(m > f * pmax)[0][0]])))
    out['WALL2_edges_ns_after_PKUP'] = edges
    Y, CL, M = load_aligned([223009, 223011], chans=(1, 4))
    t = np.arange(*WIN)
    rng = np.random.default_rng(3)
    for c in (1, 4):
        for cl, users in CLASSES.items():
            s = np.where(np.isin(M['user'], users) & ~CL[c])[0]
            m, v, vn, _ = mean_var(Y[c][s].astype(np.float64), M['pk_amp'][s].astype(np.float64), slice(0, 1000))
            i0, _ = onset(m, m[:1000].std(), 1000)
            a10, a50 = v_times(v, i0)
            floor = np.percentile(Y[c][s], 10, axis=0)
            fl = np.zeros_like(m); fl[i0:i0 + 200] = np.clip(floor[i0:i0 + 200], 0, None)
            mm = m - fl
            j0, _ = onset(mm, mm[:1000].std(), 1000)
            bx = uniform_filter1d(mm, 50); plat = bx[j0:j0 + 500].max(); j50 = j0 + np.where(mm[j0:] > 0.5 * plat)[0][0]
            bs10, bs50 = [], []
            for _ in range(200 if cl == 'ded' else 100):
                k = rng.choice(s, len(s))
                mb, vb, _, _ = mean_var(Y[c][k].astype(np.float64), M['pk_amp'][k].astype(np.float64), slice(0, 1000))
                x10, x50 = v_times(vb, i0); bs10.append(x10); bs50.append(x50)
            out[f'MGAS{c}_{cl}'] = dict(n=int(len(s)), t_mean_onset=float(t[i0]), t_V10=float(t[a10]), t_V10_err=float(np.std(bs10)),
                                        t_V50=float(t[a50]), t_V50_err=float(np.std(bs50)),
                                        t_floor_removed_onset=float(t[j0]), bulk_half=float(t[j50]),
                                        V10_minus_mean_onset=float(a10 - i0), V50_minus_mean_onset=float(a50 - i0))
            print(c, cl, out[f'MGAS{c}_{cl}'])
    print(edges)
    json.dump(out, open(f'{RES}/timing.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
