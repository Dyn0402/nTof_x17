#!/usr/bin/env python3
"""capsule_b12.py -- where is the 3He capsule, from the electrons of 12B decays in its carbon wrap?

After ~25 ms almost every track is an electron from 12B, which the flash's fast neutrons make in the CFRP wrap (rerun/ntof/pass2/pair_deficit).  Carbon does not absorb
fast neutrons noticeably, so the source is the whole wrap weighted by the fast beam, not the nose that thermal captures light up (capsule_pose.py).

Model: decay points = fast-beam rays (EAR2 transport, 14-100 MeV, beam centre x_b, z_b) x the posed CFRP wrap.  Tracks = the Geant4 12B sample (1e7 decays, measured trigger
edges), each moved from its own decay point to the new one, plus the reconstruction error drawn from the digitised 12B tracks of similar angle.
Estimators = capsule_pose.estimators, the same for data and model.

    capsule_b12.py lib | data | closure | nominal"""
import glob, sys
from concurrent.futures import ProcessPoolExecutor as PP
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sept26_prelim_analysis import capsule_pose as P, capsule_tof as CT, same_chamber_g4 as G, paths
W = Path('/media/ucla/work/ntof_pass2/g4lib2'); OUT = paths.out('capsule_b12'); LIB = OUT / 'b12_tracks.parquet'
ARMS = 'DBAC'; WM = 35.1; TM = .5; EDGE = (.285e6, 3.2e6); WIN = {'40-75': (40, 75), '25-40': (25, 40), '12-20': (12, 20)}
SU = {'A': 1., 'C': -1., 'D': 1., 'B': -1.}
VTX = Path.home() / 'CLionProjects/MX17_Full_Geant_ntof'


def _one(fp):
    d = pd.read_parquet(fp, columns=['event', 'arm', 'w_min', 'w_max', 'op', 'ox', 'oy', 'oz', 'u0', 'v0', 'w0', 'gx0', 'gy0', 'gz0', 'px0', 'py0', 'pz0', 'ke0', 'wall_bar_eV', 'plas_bar_eV'])
    return d[(d.op == 'Radioactivation') & (d.w_max - d.w_min >= 20) & (d.ke0 > 3)].assign(trig=lambda x: (x.wall_bar_eV >= EDGE[0]) & (x.plas_bar_eV >= EDGE[1])).drop(columns=['wall_bar_eV', 'plas_bar_eV'])


def lib_step():
    F = sorted(glob.glob(str(W / 'parts_b12/*.parquet')))
    with PP(8) as p: L = pd.concat(p.map(_one, F, chunksize=20), ignore_index=True)
    out = []
    for k, a in enumerate(ARMS):
        R, t, res = G.frame(L, k); q = L[L.arm == k].copy(); d = np.c_[q.px0, q.py0, q.pz0] @ R.T
        q['tu'], q['tv'] = d[:, 0] / d[:, 2], d[:, 1] / d[:, 2]; q['um'], q['vm'] = q.u0 + q.tu * (WM - q.w0), q.v0 + q.tv * (WM - q.w0)
        o = np.c_[q.ox, q.oy, q.oz] @ R.T; q['ou'], q['ov'], q['ow'] = o.T; q['a'] = a; q['g'] = inside(a, q.um, q.vm, q.tu, q.tv, 25)
        z = q[inside(a, q.um, q.vm, q.tu, q.tv, -25)]; e = np.arange(3, 14.1, .5); h = np.histogram(z.ke0, e)[0]; ht = np.histogram(z.ke0[z.trig], e)[0]; q['pt'] = np.interp(q.ke0, (e[1:] + e[:-1]) / 2, ht / np.maximum(h, 1)); out.append(q[(q.tu.abs() < .6) & (q.tv.abs() < .6) & (np.random.default_rng(k).random(len(q)) < q.pt)]); print(a, len(out[-1]), 'R', R.round(2).tolist(), 't', np.round(t, 2), 'frame residual', res)
    L = pd.concat(out)[['a', 'um', 'vm', 'tu', 'tv', 'ou', 'ov', 'ow', 'ox', 'oy', 'oz', 'ke0', 'trig']].reset_index(drop=True); L.to_parquet(LIB); return L


PW = {'D': 220.2, 'B': 216.2, 'A': 218.2, 'C': 216.2}                       # middle of the plastic bars, from the chamber's front face


def inside(a, u, v, tu, tv, grow=0.):
    """Does the line pass through the two plastic bars (400 x 300 mm, centred on the chamber's own middle, u = 0 v = 0)?"""
    d = PW[a] - WM; return (np.abs(u + tu * d) < 201.7 + grow) & (np.abs(v + tv * d) < 150 + grow)


@lru_cache(None)
def lib(a):
    """12B electrons in the gap, thinned with the trigger efficiency at their energy.  The bars' acceptance (inside) must be applied AFTER a track is moved."""
    L = pd.read_parquet(LIB); return L[L.a == a].reset_index(drop=True)


@lru_cache(None)
def resid(a):
    """Reconstruction errors (reco - truth) of the digitised lone 12B tracks: du, dv at the mesh, dtu, dtv, with the true tans."""
    R = pd.read_parquet(W / f'b12_digi/b12_{a}.parquet'); R = R[R.file == 'lone']
    q = lambda c: R[c].astype('boolean').fillna(False).astype(bool)
    R = R[q('x_quality_ok') & q('y_quality_ok')]; from ntof_cosmics.g4_digi.digitise import y_view
    vr, tvr = y_view(R); r = pd.DataFrame(dict(tu=R.tan_u, tv=R.tan_v, du=-(R.x_p0 - P.HALF) - R.u_mesh, dv=vr - R.v_mesh, dtu=0., dtv=np.asarray(tvr, float) - R.tan_v)).astype(float)
    s = np.sign(np.corrcoef(R.x_tan_theta.astype(float), R.tan_u.astype(float))[0, 1]); r['dtu'] = s * R.x_tan_theta.astype(float) - R.tan_u
    return r[np.isfinite(r).all(axis=1)].reset_index(drop=True)


if __name__ == '__main__':
    pd.set_option('display.width', 220); st = sys.argv[1]
    if st == 'lib':
        lib_step()
        for a in 'AC': print(a, len(resid(a)), resid(a)[['du', 'dv', 'dtu', 'dtv']].quantile([.16, .5, .84]).round(4).to_string())
    if st == 'data':
        d = CT.load('pass1', ('A', 'C', 'D', 'B')); rows = []; H = []
        for a, g in d.groupby('arm'):
            for n, (lo, hi) in WIN.items():
                s = g[(g.ms >= lo) & (g.ms < hi)]; e = P.estimators(s); h = e.pop('shear'); rows.append(dict(arm=a, window=n, **e)); H += [dict(arm=a, window=n, h=x[0], x=x[1], err=x[2], n=x[3]) for x in h]
            g[g.ms >= 12][['run', 'arm', 'ms', 'pos', 'disp', 'p0_y', 'hgt', 'wall']].to_parquet(OUT / f'late_{a}.parquet')
        pd.DataFrame(rows).to_csv(OUT / 'data.csv', index=False); pd.DataFrame(H).to_csv(OUT / 'data_shear.csv', index=False); print(pd.DataFrame(rows).round(3).to_string())
