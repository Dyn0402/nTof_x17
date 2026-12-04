#!/usr/bin/env python3
"""
design_ana.py -- light collection of the candidate designs (g4/scan_design.py runs).

For each design: the probability that a scintillation photon emitted at a random point of
the liquid becomes a photoelectron, summed over the PMTs (P_sum) and per end; its profile
along the bar; the uniformity of the sum; and the photoelectrons per MeV at the nominal
light yield (10 000 photons/MeV, typical bialkali QE, 90 % collection) and on the scale the
n_TOF data calibrate (`--scale`, from compare_c4.py: the factor between the model and the
real cells).

    python -m ntof_liquid_study.design_ana [--set-dir <dir>] [--scale s]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import uproot

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study'
LY = 10000.0


def load(path: Path) -> tuple[pd.DataFrame, dict]:
    cfg = dict(l.split('=', 1) for l in path.with_suffix('.root.cfg').read_text().split('\n') if '=' in l)
    t = uproot.open(path)['ev'].arrays(['x0', 'y0', 'z0', 'npe', 'npe0', 'npe1', 'npe2', 'npe3'], library='pd')
    return t, cfg


def analyse(t: pd.DataFrame, cfg: dict) -> tuple[dict, pd.DataFrame]:
    nph = float(cfg['src_nph'])
    X = float(cfg['box_x']) / 2
    nper = int(cfg['pmt_per_end'])
    ends = int(cfg['pmt_ends'])
    p = t.npe / nph
    # end sums: copy numbers 0..nper-1 at +x, nper..2nper-1 at -x
    e_plus = sum(t[f'npe{i}'] for i in range(nper)) / nph
    e_minus = sum(t[f'npe{i}'] for i in range(nper, 2 * nper)) / nph if ends == 2 else 0 * p
    xb = np.linspace(-X, X, 12)
    xc = 0.5 * (xb[1:] + xb[:-1])
    ix = np.clip(np.digitize(t.x0, xb) - 1, 0, len(xc) - 1)
    prof = pd.DataFrame(dict(x=xc, p_sum=[p[ix == i].mean() for i in range(len(xc))],
                             p_plus=[e_plus[ix == i].mean() for i in range(len(xc))],
                             p_minus=[e_minus[ix == i].mean() for i in range(len(xc))]))
    # uniformity: local mean in 2.5 cm cubes, rms over the volume (removes the photon statistics)
    cube = 2.5
    key = (np.floor(t.x0 / cube).astype(int).astype(str) + '_' + np.floor(t.y0 / cube).astype(int).astype(str) + '_'
           + np.floor(t.z0 / cube).astype(int).astype(str))
    grp = p.groupby(key)
    loc = grp.mean()
    # subtract the statistical part: each cube mean has variance var_within / n
    stat = (grp.var(ddof=1) / grp.count()).mean()
    var_true = max(float(loc.var()) - float(stat), 0.0)
    pm = float(p.mean())
    r = dict(p_mean=pm, pe_per_mev_nominal=LY * pm, rms_rel=float(np.sqrt(var_true) / loc.mean()),
             end_ratio=float(prof.p_sum.min() / prof.p_sum.max()),
             volume_l=float(cfg['box_x']) * float(cfg['box_y']) * float(cfg['box_z']) / 1000,
             n_pmt=nper * ends, r_pc=float(cfg['pmt_r_pc']), wall=cfg['wall'], wrap=cfg.get('wrap'),
             box=f"{cfg['box_x']}x{cfg['box_y']}x{cfg['box_z']}")
    return r, prof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set-dir', default=str(WORK / 'g4' / 'design'))
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--out', default=str(WORK / 'design'))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, profs = [], []
    for f in sorted(Path(args.set_dir).glob('*.root')):
        try:
            t, cfg = load(f)
        except Exception as e:  # noqa: BLE001  (a run still being written)
            print('skip', f.name, e)
            continue
        r, prof = analyse(t, cfg)
        r['design'] = f.stem
        r['pe_per_mev_scaled'] = r['pe_per_mev_nominal'] * args.scale
        rows.append(r)
        profs.append(prof.assign(design=f.stem))
    T = pd.DataFrame(rows).set_index('design')
    T.to_csv(out / 'designs.csv')
    pd.concat(profs).to_csv(out / 'design_profiles.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(T.round(4))


if __name__ == '__main__':
    main()
