#!/usr/bin/env python3
"""
eresp_ana.py -- the response of the candidate bars to electrons of X17 energies (g4/scan_design.py set e1).

Electrons of 3, 6, 9 and 12 MeV enter a bar through its broad face (1 cm of acrylic first), uniformly over the face,
within 37 degrees of the normal.  The runs use a light yield of LY_E = 2000 photons/MeV with Cherenkov light off, so
each photoelectron count is f = 10000 / LY_E = 5 times too small.  We scale it up by f; the scaled count then has f
times the Poisson variance of a real count, so we subtract the excess, (f - 1) * mean, from the variance.

For each design and energy: the mean photoelectrons, the photoelectrons per MeV deposited in the liquid, and the
relative resolution of the photoelectron sum (sigma / mean), split into the part from the energy deposit (leakage,
the acrylic window) and the part from the light collection (position dependence and photon statistics).

    python -m ntof_liquid_study.eresp_ana
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import uproot

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study'
LY = 10000.0


def main():
    rows = []
    for f in sorted((WORK / 'g4' / 'design').glob('e_*MeV.root')):
        m = re.match(r'e_(.+)_(\d+)MeV', f.stem)
        design, E = m.group(1), float(m.group(2))
        cfg = dict(l.split('=', 1) for l in f.with_suffix('.root.cfg').read_text().split('\n') if '=' in l)
        fac = LY / float(cfg['ly'])
        try:
            t = uproot.open(f)["ev"].arrays(["edep", "npe"], library="np")
        except Exception:  # noqa: BLE001  (a run still being written)
            continue
        e, n = t['edep'], t['npe'] * fac
        ok = e > 0.1 * E                  # the electron reached the liquid
        e, n = e[ok], n[ok]
        mean = n.mean()
        var = max(n.var() - (fac - 1) * mean, 0.0)
        k = n / e                         # pe per MeV deposited, event by event
        kvar = max(k.var() - (fac - 1) * (k.mean() / e.mean()), 0.0)
        rows.append(dict(design=design, E_MeV=E, n=int(ok.sum()), frac_reach=float(ok.mean()),
                         edep_mean=float(e.mean()), edep_rel_sigma=float(e.std() / e.mean()),
                         pe_mean=float(mean), pe_per_mev_dep=float(n.sum() / e.sum()),
                         pe_rel_sigma=float(np.sqrt(var) / mean),
                         collection_rel_sigma=float(np.sqrt(kvar) / k.mean())))
    T = pd.DataFrame(rows).sort_values(['design', 'E_MeV'])
    out = WORK / 'design'
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / 'eresp.csv', index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(T.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
