"""Primary electrons that a minimum-ionising particle leaves in the drift gap, per gas.

A 1 GeV muon is shot from the beam axis perpendicular into chamber A (one chamber, MM only, no
target) with MX17_Full_Geant --single, for every gas of configs.py.  The energy deposited in the
drift gas within G mm of the mesh (G = 6, 11, 16, 30) is converted to electrons with the
mixture W of GasProperties (Garfield++: ICRU W values, linear in the mole fraction).

Output: results/mip_primaries.csv (mean, median and truncated mean of the electrons per crossing).
"""
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import uproot

HERE = Path(__file__).resolve().parent
BIN = Path.home() / 'CLionProjects/MX17_Full_Geant_gflash/build-cfg/mx17_full_sim'
OUT = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/earlier/g4_configs/mip'
ENV = dict(os.environ, LD_LIBRARY_PATH=f"{Path.home()}/Software/geant4-11.4.3/lib:{Path.home()}/Software/root_6_40/lib")
MESH_W = 35.1101       # mm, printed by the build ("Mesh front at w = ...")
COMP_W = {'Ar': 26.4, 'Ne': 35.4, 'He': 41.3, 'CO2': 33.0, 'CF4': 34.3, 'C2H6': 25.0, 'iC4H10': 23.4}
MIX = {'ArIso9010': {'Ar': .90, 'iC4H10': .10}, 'HeEth': {'He': .965, 'C2H6': .035},
       'ArCO2': {'Ar': .70, 'CO2': .30}, 'ArCF4': {'Ar': .90, 'CF4': .10},
       'ArCF4Iso': {'Ar': .88, 'CF4': .10, 'iC4H10': .02}, 'ArCF4CO2': {'Ar': .45, 'CF4': .40, 'CO2': .15},
       'NeIso': {'Ne': .95, 'iC4H10': .05}}
N = 4000


def mixture_w(g):
    return sum(f * COMP_W[c] for c, f in MIX[g].items())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in MIX:
        f = OUT / f'mip_{g}_t0.root'
        if not f.exists():
            cmd = [str(BIN), '-n', str(N), '-t', '1', '-s', '11', '-g', g, '-o', str(OUT / f'mip_{g}'),
                   '--single', 'mu-', '1000', '90', '90', '--target', 'none', '--arms', 'A', '--mm-only']
            with open(OUT / f'mip_{g}.log', 'w') as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=ENV, cwd=OUT, check=True)
        h = uproot.open(f)['HitTree'].arrays(['eventID', 'armID', 'detType', 'w', 'edep'], library='pd')
        h = h[(h['armID'] == 2) & (h['detType'] == 'DriftGas')]
        h['d'] = MESH_W - h['w']
        W = mixture_w(g)
        row = dict(gas=g, W_eV=W, events=N)
        for G in (0.5, 6, 11, 16, 30):
            q = h[h['d'] < G].groupby('eventID')['edep'].sum().reindex(range(N), fill_value=0.0).values / W
            qs = np.sort(q)
            row[f'mean_{G}mm'] = q.mean()
            row[f'mean_err_{G}mm'] = q.std(ddof=1) / np.sqrt(N)
            row[f'median_{G}mm'] = np.median(q)
            row[f'trunc70_{G}mm'] = qs[:int(0.7 * N)].mean()
        rows.append(row)
        print(g, f"W {W:.2f}  30 mm: mean {row['mean_30mm']:.0f}  median {row['median_30mm']:.0f}"
              f"  6 mm: mean {row['mean_6mm']:.0f}", flush=True)
        f.unlink()
    (HERE / 'results').mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(HERE / 'results/mip_primaries.csv', index=False, float_format='%.4g')


if __name__ == '__main__':
    main()
