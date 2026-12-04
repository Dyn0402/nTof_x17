#!/usr/bin/env python3
"""
scan_ntof.py -- run lsopt for named configurations of the n_TOF cell (muons over the face).

Each configuration is a set of Config overrides on top of BASE.  Muons are thrown
uniformly over the face (2 cm inside the edges) with cos(theta) uniform in [0.6, 1]
(reweighted to the data's angles in the comparison).  The light yield is reduced to
LY_SCAN and Cherenkov light is off, so that every photon count scales by LY / LY_SCAN
exactly; the comparison restores the full yield (see compare_c4.py).

    python ntof_liquid_study/g4/scan_ntof.py <set> [--n 20000] [--threads 14] [--only name,...]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LSOPT = HERE / 'build' / 'lsopt'
G4ENV = Path.home() / 'Software/geant4-11.4.3/bin/geant4.sh'
OUT = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study' / 'g4' / 'scan'
LY_SCAN = 1000

BASE = dict(geom='ntof', src='muon', src_random_face=1, src_xmin=-20.3, src_xmax=20.3,
            src_ymin=-20.3, src_ymax=20.3, src_cosmin=0.6, ly=LY_SCAN, cerenkov=0)

# gravity: A/D cells lie with the neck horizontal -> cell +x is down (vessel roll -90 deg);
# B/C stand with the neck (PMT) up -> cell -y is down.
T3 = dict(tau1=3.0, f1=0.85, f2=0.12)   # a faster liquid (the measured pulse shape)

SETS = {
    'h1': {   # first hypothesis scan
        'nom':        dict(gravity='+x'),
        'R80':        dict(gravity='+x', metal_R0=0.80),
        'R70':        dict(gravity='+x', metal_R0=0.70),
        'R60':        dict(gravity='+x', metal_R0=0.60),
        'att2':       dict(gravity='+x', liq_att_m=2.0),
        'att07':      dict(gravity='+x', liq_att_m=0.7),
        'ground':     dict(gravity='+x', metal_finish='ground', metal_sigma_alpha=0.2),
        'flat':       dict(gravity='+x', ntof_bulge_cm=0),
        'C_air300':   dict(gravity='-y', air_ml=300),
        'C_air1000':  dict(gravity='-y', air_ml=1000),
        'C_air2000':  dict(gravity='-y', air_ml=2000),
    },
    'h2': {   # dark / diffuse liners (what the liquid touches is unknown: Al, oxide, CFRP, epoxy)
        'spec50':     dict(gravity='+x', ntof_liner='specular', liner_R=0.50),
        'spec30':     dict(gravity='+x', ntof_liner='specular', liner_R=0.30),
        'spec10':     dict(gravity='+x', ntof_liner='specular', liner_R=0.10),
        'spec03':     dict(gravity='+x', ntof_liner='specular', liner_R=0.03),
        'lamb50':     dict(gravity='+x', ntof_liner='lambert', liner_R=0.50),
        'lamb10':     dict(gravity='+x', ntof_liner='lambert', liner_R=0.10),
        'spec10_flat': dict(gravity='+x', ntof_liner='specular', liner_R=0.10, ntof_bulge_cm=0),
        'C_spec10_air1000': dict(gravity='-y', ntof_liner='specular', liner_R=0.10, air_ml=1000),
    },
    'h3': {   # dark walls with a faster liquid (the measured pulse is narrower than LAB + PPO at 4.4 ns)
        'black_t3':   dict(gravity='+x', ntof_liner='specular', liner_R=0.0, tau1=3.0, f1=0.85, f2=0.12),
        'spec05_t3':  dict(gravity='+x', ntof_liner='specular', liner_R=0.05, tau1=3.0, f1=0.85, f2=0.12),
        'lamb05_t3':  dict(gravity='+x', ntof_liner='lambert', liner_R=0.05, tau1=3.0, f1=0.85, f2=0.12),
        'spec20_t3':  dict(gravity='+x', ntof_liner='specular', liner_R=0.20, tau1=3.0, f1=0.85, f2=0.12),
        'black_t3_flat': dict(gravity='+x', ntof_liner='specular', liner_R=0.0, tau1=3.0, f1=0.85, f2=0.12,
                              ntof_bulge_cm=0),
        'C_black_t3':  dict(gravity='-y', ntof_liner='specular', liner_R=0.0, tau1=3.0, f1=0.85, f2=0.12),
        'C_black_t3_air500': dict(gravity='-y', ntof_liner='specular', liner_R=0.0, tau1=3.0, f1=0.85, f2=0.12,
                                  air_ml=500),
        'C_black_t3_air1500': dict(gravity='-y', ntof_liner='specular', liner_R=0.0, tau1=3.0, f1=0.85, f2=0.12,
                                   air_ml=1500),
    },
    'h4': {   # partly reflecting walls with the faster liquid
        'spec70_t3':  dict(gravity='+x', ntof_liner='specular', liner_R=0.70, **T3),
        'spec50_t3':  dict(gravity='+x', ntof_liner='specular', liner_R=0.50, **T3),
        'spec40_t3':  dict(gravity='+x', ntof_liner='specular', liner_R=0.40, **T3),
        'spec30_t3':  dict(gravity='+x', ntof_liner='specular', liner_R=0.30, **T3),
        'lamb30_t3':  dict(gravity='+x', ntof_liner='lambert', liner_R=0.30, **T3),
        'lamb50_t3':  dict(gravity='+x', ntof_liner='lambert', liner_R=0.50, **T3),
        'R60_t3':     dict(gravity='+x', metal_R0=0.60, **T3),
        'nom_t3':     dict(gravity='+x', **T3),
        'att07_t3':   dict(gravity='+x', liq_att_m=0.7, **T3),
        'C_spec50_t3':         dict(gravity='-y', ntof_liner='specular', liner_R=0.50, **T3),
        'C_spec50_t3_air500':  dict(gravity='-y', ntof_liner='specular', liner_R=0.50, air_ml=500, **T3),
        'C_spec50_t3_air1500': dict(gravity='-y', ntof_liner='specular', liner_R=0.50, air_ml=1500, **T3),
        'C_nom_t3_air1000':    dict(gravity='-y', air_ml=1000, **T3),
    },
}


def run(name: str, over: dict, n: int, threads: int, seed: int, lsopt: str = str(LSOPT)) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f'{name}.root'
    cfg = {**BASE, **over}
    args = [lsopt, '--out', str(out), '--n', str(n), '--threads', str(threads), '--seed', str(seed)]
    for k, v in cfg.items():
        args += ['--set', f'{k}={v}']
    cmd = f'source {G4ENV} >/dev/null 2>&1 && ' + ' '.join(f"'{a}'" for a in args)
    t0 = time.time()
    with open(OUT / f'{name}.log', 'w') as log:
        subprocess.run(['bash', '-c', cmd], stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'{name}: {time.time() - t0:.0f} s -> {out}', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('set')
    ap.add_argument('--n', type=int, default=20000)
    ap.add_argument('--threads', type=int, default=14)
    ap.add_argument('--only', default='')
    ap.add_argument('--lsopt', default=str(LSOPT))
    args = ap.parse_args()
    only = set(filter(None, args.only.split(',')))
    for i, (name, over) in enumerate(SETS[args.set].items()):
        if only and name not in only:
            continue
        run(name, over, args.n, args.threads, seed=1000 + i, lsopt=args.lsopt)


if __name__ == '__main__':
    main()
