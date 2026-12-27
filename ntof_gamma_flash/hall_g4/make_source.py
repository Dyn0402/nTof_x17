#!/usr/bin/env python3
"""Primaries for hall_g4 from n_TOF's phase-4 FLUKA dump (EAR2.bin).

Each dump particle (neutron or photon leaving the target assembly toward EAR2, at
y ~ 37 cm, inside the 16 cm tube, within 5 deg of vertical) is treated as a point
source that emits isotropically inside the 5 deg dump cone, as n_TOF's transport code
does. A ray is thrown from the source point to a point Q on a disk of radius RDISK
(default 16 cm = the tube) at the second-collimator entrance (y = 1518.27 cm).
The disk is sampled in annuli (stratified, to favour the aperture), and the ray
is dropped if it does not pass the first collimator (r = 10 cm at 7.40 and 8.40 m).

Weight of a throw, per pulse of 8.5e12 protons:
    w = w_dump * (PULSE / protons) * (W_class / sum w_dump picked) ...
in practice: dump entries of a class are picked with probability w_i / W_class, so
    w = (W_class * PULSE / protons / N_class) * A_s cos(theta) / (d^2 Omega_cone p_s)
with A_s the annulus area, p_s its sampling probability and Omega_cone = 2 pi (1 - cos 5 deg).

The primary starts at y = 1505 cm on the ray (inside the vacuum tube below the
collimator), with the dump time plus the flight time.

Output (one file per class): float32 x, y, z (G4 frame: X = x + 10.8, Y = z - 9.86,
Z = height, cm), ux, uy, uz, E (MeV), t (ns), w (per pulse), r_disk (cm), int32 type
(0 neutron, 1 photon), int32 index; plus a JSON with the class totals.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('vx', '<f4'), ('vy', '<f4'), ('vz', '<f4'),
               ('E', '<f4'), ('t', '<f4'), ('w', '<f4'), ('ij', 'i1'), ('pad', 'V3')])
OUT_DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('ux', '<f4'), ('uy', '<f4'), ('uz', '<f4'),
                   ('E', '<f4'), ('t', '<f4'), ('w', '<f4'), ('rdisk', '<f4'), ('type', '<i4'), ('idx', '<i4')])
X0, Z0 = -10.8, 9.86
PROTONS_PER_RUN = 1.0e5         # was 5e4 (wrong) until 2026-12-27: with files made since then the scale to the measured flux is 0.86, not 0.43
PULSE = 8.5e12
COS5 = np.cos(np.radians(5.0))
OMEGA_CONE = 2 * np.pi * (1 - COS5)
Y_DISK = 1518.27
Y_START = 1505.0
FIRST_COLL = ((740.0, 10.0), (840.0, 10.0))     # (height cm, radius cm), july2021
C_CM_NS = 29.9792458
M_N = 939.565            # MeV

# classes: (name, type, E range MeV, dump-time range ns)
CLASSES = {
    'n0': (8, (1e-3, 0.05), (0, np.inf)),
    'n1': (8, (0.05, 1.0), (0, np.inf)),
    'n2': (8, (1.0, 10.0), (0, np.inf)),
    'n3': (8, (10.0, 100.0), (0, np.inf)),
    'n4': (8, (100.0, 1e6), (0, np.inf)),
    'g0': (7, (0, 1e6), (0, 1000.0)),
    'g1': (7, (0, 1e6), (1000.0, 1e5)),
    # aperture-only classes (run with --annuli 0,3.5 --pann 1): the field at the chambers comes only from
    # rays that enter the collimator aperture (checked with the full-disk classes above)
    'a2': (8, (1.0, 10.0), (0, np.inf)),
    'a3': (8, (10.0, 100.0), (0, np.inf)),
    'a4': (8, (100.0, 1e6), (0, np.inf)),
    'ag': (7, (0, 1e6), (0, 1000.0)),
}
CLASS_ID = {'n0': 0, 'n1': 1, 'n2': 2, 'n3': 3, 'n4': 4, 'g0': 5, 'g1': 6, 'a2': 7, 'a3': 8, 'a4': 9, 'ag': 10}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ps', default=os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'),
                                                 'nTof_x17/gamma_flash/fluka/ph4'))
    ap.add_argument('--out', default=os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'),
                                                  'nTof_x17/gamma_flash/hall_g4/source'))
    ap.add_argument('--n', default='n0:2e5,n1:4e5,n2:4e5,n3:4e5,n4:4e5,g0:4e5,g1:2e5',
                    help='throws per class (before the first-collimator check)')
    ap.add_argument('--annuli', default='0,4,8,16', help='disk annulus edges, cm')
    ap.add_argument('--pann', default='0.5,0.25,0.25', help='sampling probability per annulus')
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    fs = sorted(glob.glob(f'{a.ps}/**/*EAR2.bin', recursive=True))
    d = np.concatenate([np.fromfile(f, DT) for f in fs])
    protons = len(fs) * PROTONS_PER_RUN
    scale = PULSE / protons
    edges = np.array([float(v) for v in a.annuli.split(',')])
    pann = np.array([float(v) for v in a.pann.split(',')])
    pann = pann / pann.sum()
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    nreq = {k: int(float(v)) for k, v in (kv.split(':') for kv in a.n.split(','))}
    summary = dict(n_files=len(fs), protons=protons, pulse=PULSE, y_disk=Y_DISK, y_start=Y_START, classes={})
    if (out / 'source_summary.json').exists():          # add to the classes made earlier
        summary['classes'] = json.load(open(out / 'source_summary.json'))['classes']

    E_all = d['E'].astype(np.float64) * 1e3            # MeV
    t_all = d['t'].astype(np.float64) * 1e9            # ns
    for name, (ij, (elo, ehi), (tlo, thi)) in CLASSES.items():
        if name not in nreq:
            continue
        sel = np.nonzero((d['ij'] == ij) & (E_all >= elo) & (E_all < ehi) & (t_all >= tlo) & (t_all < thi))[0]
        wd = d['w'][sel].astype(np.float64)
        Wc = wd.sum()
        N = nreq[name]
        pick = sel[rng.choice(len(sel), N, p=wd / Wc)]
        s = d[pick]
        px = s['x'].astype(np.float64) - X0
        pz = s['z'].astype(np.float64) - Z0
        py = s['y'].astype(np.float64)
        k = rng.choice(len(pann), N, p=pann)
        r = np.sqrt(edges[k] ** 2 + rng.random(N) * (edges[k + 1] ** 2 - edges[k] ** 2))
        phi = 2 * np.pi * rng.random(N)
        qx, qz = r * np.cos(phi), r * np.sin(phi)
        dx, dy, dz = qx - px, Y_DISK - py, qz - pz
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        cos_t = dy / dist
        g = area[k] * cos_t / (dist ** 2 * OMEGA_CONE * pann[k])
        w = Wc * scale / N * g
        ok = np.ones(N, bool)
        for yc, rc in FIRST_COLL:
            f = (yc - py) / dy
            ok &= (px + f * dx) ** 2 + (pz + f * dz) ** 2 <= rc * rc
        ok &= cos_t > COS5
        f = (Y_START - py) / dy
        sx, sz = px + f * dx, pz + f * dz
        path = f * dist                                    # cm from the dump point to the start point
        E = s['E'].astype(np.float64) * 1e3
        if ij == 8:
            gam = 1 + E / M_N
            beta = np.sqrt(1 - 1 / gam ** 2)
        else:
            beta = np.ones(N)
        t = s['t'].astype(np.float64) * 1e9 + path / (beta * C_CM_NS)
        o = np.zeros(int(ok.sum()), OUT_DT)
        o['x'], o['y'], o['z'] = sx[ok], sz[ok], Y_START
        o['ux'], o['uy'], o['uz'] = (dx / dist)[ok], (dz / dist)[ok], (dy / dist)[ok]
        o['E'], o['t'], o['w'], o['rdisk'] = E[ok], t[ok], w[ok], r[ok]
        o['type'] = 0 if ij == 8 else 1
        o['idx'] = np.arange(len(o)) + CLASS_ID[name] * 100_000_000
        perm = rng.permutation(len(o))
        o = o[perm]
        o.tofile(out / f'src_{name}.bin')
        # bookkeeping: weight at the disk, by annulus, and the in-aperture part (r < 3.5 at the entrance)
        rows = {}
        for i in range(len(pann)):
            m = ok & (k == i)
            rows[f'ann_{edges[i]:g}_{edges[i + 1]:g}'] = float(w[m].sum())
        summary['classes'][name] = dict(n_dump=int(len(sel)), W_dump=float(Wc), W_dump_per_proton=float(Wc / protons),
                                        n_throws=N, n_kept=int(ok.sum()), w_disk_per_pulse=float(w[ok].sum()),
                                        w_blocked_first_coll=float(w[~ok].sum()),
                                        w_in_aperture_r35=float(w[ok & (r < 3.5)].sum()), by_annulus=rows,
                                        annuli_cm=edges.tolist(), p_annuli=pann.tolist(), seed=a.seed)
        print(name, summary['classes'][name], flush=True)
    with open(out / 'source_summary.json', 'w') as f:
        json.dump(summary, f, indent=1)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
