#!/usr/bin/env python3
"""field_cage_currents.py [--hv DIR] -- the field-cage resistor chain, from the drift-cathode current on the bench.

The cathode draws no current except through the field-cage chain, so the drift channel's vmon / imon is the
resistance of the chain. This reads the CAEN monitor of every June bench sub-run (hv_monitor.csv, the
'<board>:<ch> vmon/imon' columns of the run's drift channel), and uses the measured voltage (vmon), not the
voltage in the sub-run name. Boards are identified by the run-config description, as in
rerun/paper1_ops/currents/hv_currents.py (the config names were renumbered between nights).

Inputs: <hv>/<run>/run_config.json and <hv>/<run>/<subrun>/hv_monitor.csv, copied from EOS cosmic_bench
(default $WORK_DATA/claude-jobs/17c92c46/hv, the copy made for hv_currents.py on 2026-11-02).
Writes out/field_cage_currents.json next to this script.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'rerun' / 'paper1_ops' / 'currents'))
from hv_currents import AMBIGUOUS_RUNS, board_of  # noqa: E402

PUBLIC = {'det3': 'A', 'det2': 'B', 'det6': 'C', 'det7': 'D', 'det4': 'E'}
OUT = Path(__file__).resolve().parent / 'out' / 'field_cage_currents.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hv', default=os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'),
                                                 'claude-jobs/17c92c46/hv'))
    a = ap.parse_args()
    rows = []
    for rd in sorted(glob.glob(os.path.join(a.hv, '*'))):
        run = os.path.basename(rd)
        if run in AMBIGUOUS_RUNS or not os.path.exists(os.path.join(rd, 'run_config.json')):
            continue
        cfg = json.load(open(os.path.join(rd, 'run_config.json')))
        dets = [d for d in cfg['detectors'] if d['name'].startswith('mx17') and 'drift' in d.get('hv_channels', {})]
        for f in sorted(glob.glob(os.path.join(rd, '*', 'hv_monitor.csv'))):
            try:
                H = pd.read_csv(f)
            except Exception:
                continue
            for d in dets:
                det = board_of(d.get('description'))
                if det is None:
                    continue
                b, c = d['hv_channels']['drift']
                vc, ic = f'{b}:{c} vmon', f'{b}:{c} imon'
                if vc not in H or ic not in H:
                    continue
                v = pd.to_numeric(H[vc], errors='coerce'); i = pd.to_numeric(H[ic], errors='coerce')
                ok = v > 50
                if ok.sum() < 10:
                    continue
                rows.append(dict(run=run, subrun=os.path.basename(os.path.dirname(f)), det=det, chamber=PUBLIC[det],
                                 config_name=d['name'], V=float(v[ok].median()), I_uA=float(i[ok].median())))
    T = pd.DataFrame(rows)
    T = T[T.run.str.contains('6-1[7-9]-26|6-2[0-9]-26')]          # the n_TOF batch, from 17 June (hv_currents scope)
    T['R_GOhm'] = T.V / T.I_uA / 1e3

    res = {'per_chamber': {}, 'per_run': []}
    for (ch, run), g in T.groupby(['chamber', 'run']):
        res['per_run'].append(dict(chamber=ch, run=run, n_subruns=len(g), V=[round(g.V.min(), 1), round(g.V.max(), 1)],
                                   I_uA=[round(g.I_uA.min(), 4), round(g.I_uA.max(), 4)],
                                   R_GOhm_median=round(float(g.R_GOhm.median()), 3)))
    for ch, g in T.groupby('chamber'):
        res['per_chamber'][ch] = dict(det=g.det.iloc[0], n_subruns=len(g),
                                      R_GOhm_median=round(float(g.R_GOhm.median()), 3),
                                      I_uA_range=[round(g.I_uA.min(), 4), round(g.I_uA.max(), 4)],
                                      V_range=[round(g.V.min(), 1), round(g.V.max(), 1)])
    # chamber A drift scan (27 June, resist 490 V): I against the measured V
    S = T[(T.run == 'mx17_det3_saturday_scan_6-27-26') & T.subrun.str.startswith('drift_scan')
          | (T.run == 'mx17_det3_saturday_scan_6-27-26') & (T.subrun == 'long_run_resist_490V_drift_1000V')]
    p = np.polyfit(S.V, S.I_uA, 1)
    res['A_drift_scan'] = dict(points=[[round(v, 1), round(i, 4)] for v, i in sorted(zip(S.V, S.I_uA))],
                               slope_uA_per_kV=round(p[0] * 1e3, 4), R_GOhm=round(1 / p[0] / 1e3, 3),
                               intercept_uA=round(p[1], 4))
    # one resistor: A, C, D carry three, E two (if all resistors are of one type)
    pc = res['per_chamber']
    if all(k in pc for k in 'ACDE'):
        unit3 = {k: pc[k]['R_GOhm_median'] / 3 for k in 'ACD'}
        res['per_resistor_GOhm'] = dict(**{f'{k} (/3)': round(v, 3) for k, v in unit3.items()},
                                        **{'E (/2)': round(pc['E']['R_GOhm_median'] / 2, 3)},
                                        E_over_A=round(pc['E']['R_GOhm_median'] / pc['A']['R_GOhm_median'], 3))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    for k, v in pc.items():
        print(f'{k} ({v["det"]}): R = {v["R_GOhm_median"]:.3f} GOhm  I {v["I_uA_range"]} uA  V {v["V_range"]}  '
              f'({v["n_subruns"]} sub-runs)')
    for r in res['per_run']:
        print('  ', r)
    print('A drift scan:', res['A_drift_scan'])
    print('per resistor:', res.get('per_resistor_GOhm'))
    print(f'-> {OUT}')


if __name__ == '__main__':
    main()
