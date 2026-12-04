#!/usr/bin/env python3
"""
scan_design.py -- light collection of candidate designs for the new liquid cells (LNL, 70 L).

Each design is a `box` geometry of lsopt: a bar of liquid, x = long axis (PMT ends), y =
width, z = depth.  Photons are emitted at a random point inside the liquid (src=photon,
src_uniform=1), with the scintillation spectrum, isotropic; every event records where they
started and how many photoelectrons each PMT saw.  design_ana.py turns this into pe per
MeV, its map over the bar, and the uniformity of the sum of the two ends.

PMTs (photocathode / window radius, cm): 2" = 2.3 / 2.55 (e.g. the eight 2" tubes of the
small plastics), 3" = 3.5 / 3.8.  The n_TOF 1.5" tube is 1.7 / 2.2.

    python3 ntof_liquid_study/g4/scan_design.py d1 [--n 3000] [--only a,b]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LSOPT = HERE / 'build2' / 'lsopt'
G4ENV = Path.home() / 'Software/geant4-11.4.3/bin/geant4.sh'
OUT = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study' / 'g4' / 'design'

P2 = dict(pmt_r_pc=2.3, pmt_r_glass=2.55)
P3 = dict(pmt_r_pc=3.5, pmt_r_glass=3.8)
P15 = dict(pmt_r_pc=1.7, pmt_r_glass=2.2)
BASE = dict(geom='box', src='photon', src_uniform=1, src_nph=200, box_x=55, box_y=27.5, box_z=8,
            wall='acrylic', acr_t=1.0, gap_t=0.05, wrap='diffuse', wrap_R=0.95, pmt_ends=2, pmt_per_end=1,
            ly=10000, cerenkov=0, **P2)

SETS = {
    'd1': {
        # the recommended family: 8 cm deep acrylic bars read at both ends
        'acr_tyvek_2in':      dict(),
        'acr_esr_2in':        dict(wrap='specular', wrap_R=0.98),
        'acr_black_2in':      dict(wrap='black'),
        'acr_tyvek_3in':      dict(**P3),
        'acr_tyvek_2in_1end': dict(pmt_ends=1),
        'acr_tyvek_2in_w18':  dict(box_y=18.3),
        'acr_tyvek_3in_w18':  dict(box_y=18.3, **P3),
        'acr_tyvek_2x2in_w55': dict(box_y=55, pmt_per_end=2),
        'acr_tyvek_2in_d2':   dict(box_z=2),
        'acr_tyvek_2in_d4':   dict(box_z=4),
        'acr_tyvek_2in_ground': dict(acr_finish='ground', acr_sigma_alpha=0.05),
        'acr_tyvek_2in_att1': dict(acr_att_m=1.0),
        'acr_tyvek_2in_liq3m': dict(liq_att_m=3.0),
        # reflector in contact with the liquid, same bar (the n_TOF way, but thick and two-ended)
        'al_2in':             dict(wall='metal'),
        'white93_2in':        dict(wall='white', white_R=0.93),
        'white97_2in':        dict(wall='white', white_R=0.97),
        # the n_TOF tube on a thick acrylic bar
        'acr_tyvek_15in':     dict(**P15),
    },
}

# electron response: X17 leptons (3-14 MeV) entering through the broad face, reduced light yield (see eresp_ana.py)
LY_E = 2000
E_MEV = (3, 6, 9, 12)
_ELEC = dict(src='electron', src_random_face=1, src_z=-7.5, src_cosmin=0.8, ly=LY_E, cerenkov=0, src_nph=0)
_DESIGNS_E = {
    'acr_tyvek_3in_w18':    dict(box_y=18.3, **P3),
    'acr_tyvek_3in_w18_d5': dict(box_y=18.3, box_z=5, **P3),
    'acr_tyvek_2in':        dict(),
    'acr_tyvek_3in':        dict(**P3),
    'white97_2in':          dict(wall='white', white_R=0.97),
}
SETS['e1'] = {f'e_{d}_{e}MeV': dict(**_ELEC, **o, src_E_MeV=e,
                                     src_xmin=-25, src_xmax=25,
                                     src_ymin=-(o.get('box_y', 27.5) / 2 - 1), src_ymax=o.get('box_y', 27.5) / 2 - 1)
              for d, o in _DESIGNS_E.items() for e in E_MEV}


def run(name: str, over: dict, n: int, threads: int, seed: int) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f'{name}.root'
    cfg = {**BASE, **over}
    args = [str(LSOPT), '--out', str(out), '--n', str(n), '--threads', str(threads), '--seed', str(seed)]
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
    ap.add_argument('--n', type=int, default=3000)
    ap.add_argument('--threads', type=int, default=14)
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    only = set(filter(None, args.only.split(',')))
    for i, (name, over) in enumerate(SETS[args.set].items()):
        if only and name not in only:
            continue
        run(name, over, args.n, args.threads, seed=2000 + i)




# thinner acrylic walls: the 1 cm front wall absorbs ~2.5 MeV of an X17 lepton before the liquid
SETS['e2'] = {f'e_{d}_{e}MeV': dict(**_ELEC, **o, src_E_MeV=e, src_xmin=-25, src_xmax=25, src_ymin=-8.15, src_ymax=8.15)
              for d, o in {'acr3mm_tyvek_3in_w18': dict(box_y=18.3, acr_t=0.3, **P3),
                           'acr5mm_tyvek_3in_w18': dict(box_y=18.3, acr_t=0.5, **P3)}.items() for e in E_MEV}


if __name__ == '__main__':
    main()
