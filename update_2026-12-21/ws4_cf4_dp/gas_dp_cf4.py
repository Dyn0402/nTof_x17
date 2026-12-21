#!/usr/bin/env python3
"""gas_dp_cf4.py --pass-dir PASS [--out results/gas_dp.json] -- the Magboltz D_p of the 13 known-angle rows of chamber E.

Same recipe as papers/paper2/hits_daq/sps_resim.gas_dp (the CO2 rows, 2026-11-20):
    D_p = D_T sqrt(v)
with D_T from Magboltz (cloud_basics GasGrid on results/air_merged) at the row's water and air from the SPS gas fit
(rerun/sps_gasfit/results/verdict.json), at the registry field (HV / 28.8 mm), and v the row's own drift velocity
(median |w| of the inclined view / tan 25.4 deg), since the diffusion acts over the measured drift time.

The grids: 'beam' = Ar/CF4/iC4H10 88/10/2 (all 990 air_merged files carry that composition, water and air replacing
argon), 'co2' = Ar/CO2/iC4H10 93/5/2 (all 432 files, regenerated 2026-11-20).  Checked in this script.

Rows and gas:
  run62 d600/d700       pure CF4 mixture, gas-fit group cf4_run62_ladder
  run63 d575/d625/d675  pure CF4 mixture, gas-fit group cf4_run63_ladder
  run60 ov01..ov14      the CO2 -> CF4 change.  No Magboltz grid exists for a mixture of the two mixtures.  We take
                        D_T = (1 - f) D_T(CO2, co2_run59) + f D_T(CF4, cf4_run62_ladder), with f the CF4-mixture
                        fraction of the flush model measured on run 60 itself (GAS_FLUSH_TIMELINE.md 4a: switch 20:45,
                        lag 1.72 h, tau 3.49 h) at the median t_wall of the row's events.  Both end members are kept
                        as the bounds.
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
CB = os.path.join(REPO, 'sps_beam_test_26', 'analysis', 'cloud_basics')
sys.path.insert(0, CB)
import gasmodel  # noqa: E402

ROWS = ['run60_flush__ov01', 'run60_flush__ov07', 'run60_flush__ov08', 'run60_flush__ov09', 'run60_flush__ov11',
        'run60_flush__ov12', 'run60_flush__ov13', 'run60_flush__ov14', 'run62_rot25_ladder__d600',
        'run62_rot25_ladder__d700', 'run63_rot25__d575', 'run63_rot25__d625', 'run63_rot25__d675']
STAGE_DEG = 25.4
T_SWITCH_S = 20 * 3600 + 45 * 60          # 08-01 20:45, seconds since midnight of 08-01 (t_wall's origin)
LAG_H, TAU_H = 1.72, 3.49                 # flush_run60.py, GAS_FLUSH_TIMELINE.md 4a
T_BEAM_BACK_OV07 = 91170.0


def check_grids():
    out = {}
    for gas, want in (('beam', {'cf4': 10.0, 'ic4h10': 2.0}), ('co2', {'co2': 5.0, 'ic4h10': 2.0})):
        n = bad = 0
        for p in glob.glob(os.path.join(CB, 'results', 'air_merged', f'magboltz_{gas}_*.json')):
            comp = dict(json.load(open(p))['comp'])
            n += 1
            bad += any(abs(comp.get(g, 0.0) - f) > 1e-9 for g, f in want.items())
        out[gas] = dict(files=n, wrong_mixture=bad, expected=want)
    return out


def cf4_fraction(t_s):
    t_h = (t_s - T_SWITCH_S) / 3600.0
    return float(0.0 if t_h <= LAG_H else 1.0 - np.exp(-(t_h - LAG_H) / TAU_H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pass-dir', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'gas_dp.json'))
    a = ap.parse_args()
    reg = {r['key']: r for r in csv.DictReader(open(os.path.join(REPO, 'rerun', 'sps_registry.csv')))}
    V = {t['group']: t for t in json.load(open(os.path.join(REPO, 'rerun', 'sps_gasfit', 'results', 'verdict.json')))['table']}
    grids = check_grids()
    assert grids['beam']['wrong_mixture'] == 0 and grids['co2']['wrong_mixture'] == 0, grids
    gb, gc = gasmodel.GasGrid('beam', 'air_merged'), gasmodel.GasGrid('co2', 'air_merged')
    res = {}
    for key in ROWS:
        r = reg[key]
        E = float(r['field_Vcm'])
        T = pd.read_parquet(os.path.join(a.pass_dir, key, 'events.parquet'), columns=['y_w', 'y_ok', 'y_quality_ok', 't_wall'])
        m = T.y_ok.astype(bool) & T.y_quality_ok.astype(bool)
        if key == 'run60_flush__ov07':
            m &= T.t_wall >= T_BEAM_BACK_OV07
        v = float(np.median(np.abs(T.y_w[m]))) / np.tan(np.radians(STAGE_DEG))          # mm/ns
        tw = float(np.median(T.t_wall[m]))

        def dp(DT):
            return float(DT * 1e-3 / np.sqrt(10.0) * np.sqrt(v))

        o = dict(E_Vcm=E, v_row_um_ns=v * 1e3, t_wall_median_s=tw)
        if key.startswith('run60'):
            c, b = V['co2_run59'], V['cf4_run62_ladder']
            DTc = float(gc(c['water'], c['air'], E)['DT'])
            DTb = float(gb(b['water'], b['air'], E)['DT'])
            f = cf4_fraction(tw)
            o.update(group='run60 transition', cf4_fraction=f, DT_co2_end=DTc, DT_cf4_end=DTb,
                     DT_um_rtcm=(1 - f) * DTc + f * DTb, Dp_co2_end=dp(DTc), Dp_cf4_end=dp(DTb),
                     co2_end=dict(group='co2_run59', water=c['water'], air=c['air']),
                     cf4_end=dict(group='cf4_run62_ladder', water=b['water'], air=b['air']))
        else:
            grp = 'cf4_run62_ladder' if key.startswith('run62') else 'cf4_run63_ladder'
            b = V[grp]
            o.update(group=grp, water=b['water'], air=b['air'], o2_ppm=b['o2_ppm'],
                     DT_um_rtcm=float(gb(b['water'], b['air'], E)['DT']), v_magboltz_um_ns=float(gb(b['water'], b['air'], E)['v']))
        o['Dp'] = dp(o['DT_um_rtcm'])
        res[key] = o
        print(f"{key:26s} E {E:5.1f}  v {v * 1e3:5.2f}  DT {o['DT_um_rtcm']:6.1f}  Dp {o['Dp']:.5f}"
              + (f"  f_CF4 {o['cf4_fraction']:.2f} (ends {o['Dp_co2_end']:.5f} / {o['Dp_cf4_end']:.5f})" if 'cf4_fraction' in o else ''))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(grids=grids, recipe=__doc__.strip().splitlines()[2:9], flush=dict(switch_s=T_SWITCH_S, lag_h=LAG_H, tau_h=TAU_H),
                   rows=res), open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
