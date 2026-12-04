#!/usr/bin/env python3
"""
merge_compare.py -- merge per-cell compare_c4.py outputs (compare/arm_A, arm_C, arm_D) into compare/all.

compare_c4.py runs one cell per process so that the three cells fit in parallel.  This concatenates their
summary_all.csv, picks the best position smearing per (cell, model) and the difference to the best model of the cell
(summary.csv, as compare_c4.py writes it), and copies the profiles.

    python -m ntof_liquid_study.merge_compare
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import pandas as pd

CMP = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study' / 'compare'


def main():
    out = CMP / 'all'
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    for d in sorted(CMP.glob('arm_*')):
        f = d / 'summary_all.csv'
        if f.exists():
            parts.append(pd.read_csv(f))
        for p in d.glob('profile_*.csv'):
            shutil.copyfile(p, out / p.name)
    T = pd.concat(parts, ignore_index=True)
    T.to_csv(out / 'summary_all.csv', index=False)
    B = T.loc[T.groupby(['arm', 'config']).m2lnL.idxmin()].copy()
    B['d_m2lnL'] = B.m2lnL - B.groupby('arm').m2lnL.transform('min')
    B['d_m2lnL_eff'] = B.m2lnL_eff_only - B.groupby('arm').m2lnL_eff_only.transform('min')
    B = B.sort_values(['arm', 'd_m2lnL'])
    B.to_csv(out / 'summary.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.max_rows', 200):
        print(B[['arm', 'config', 'sigma', 's_best', 's_eff', 'd_m2lnL', 'd_m2lnL_eff', 'eff_data', 'eff_model',
                 'amp_q50_data', 'amp_q50_model', 'amp_q90_data', 'amp_q90_model', 'k_centre']].round(3).to_string())


if __name__ == '__main__':
    main()
