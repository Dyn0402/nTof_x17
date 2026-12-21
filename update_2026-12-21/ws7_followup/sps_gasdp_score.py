#!/usr/bin/env python3
"""sps_gasdp_score.py -- the SPS rows of tab:tiers with the waveform fit at the bench Dp and at the gas Dp, on the same planes.

Reads the refitted pickles of sps_gasdp_refit.py (w = gas Dp, w_pass = bench Dp 0.020) and the hit-line slopes of the tiers tables
(tiers_sps_<key>.parquet, u_dream).  For each Dp the row velocity is median |w| / tan 25.4 deg, as sps_score.py.  Scores: s68, in5
and steep of tiers.score, for the waveform fit and for the hit line; the hit line without far hits (sps_outliers.json, dx4) is
divided by the slope change.  -> results/sps_gasdp.json
"""
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
HD = os.path.abspath(os.path.join(HERE, '..', '..', 'hits_daq'))
sys.path[:0] = [HD, os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))]
from tiers import score  # noqa: E402

WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
IN = os.path.join(WORK, 'paper2_update', 'ws7', 'sps_gasdp')
TS = np.tan(np.radians(25.4))


def main():
    out, robust = {}, json.load(open(os.path.join(HD, 'results', 'sps_outliers.json')))['plain_line_without_far_hits']
    for f in sorted(os.listdir(IN)):
        if not f.endswith('.pkl'):
            continue
        key = f[4:-4]
        D = pickle.load(open(os.path.join(IN, f), 'rb'))
        P = pd.DataFrame([dict(event_id=p['event_id'], w=p['w'], w0=p['w_pass'], c=p['chi2'], c0=p['chi2_pass']) for p in D['planes']])
        T = pd.read_parquet(os.path.join(WORK, 'paper2_hits', 'sps', f'tiers_sps_{key}.parquet'))
        P = P.merge(T[T.view == 'y'][['event_id', 'u_dream']], on='event_id', validate='1:1')
        o = dict(n=len(P), Dp_gas=D['meta']['gas_dp']['Dp'], better_chi2=float((P.c < P.c0).mean()),
                 sum_chi2_ratio=float(P.c.sum() / P.c0.sum()))
        rng = np.random.default_rng(1)
        aw, a0 = np.abs(P.w.to_numpy()), np.abs(P.w0.to_numpy())
        o['slope_change'] = float(np.median(aw) / np.median(a0) - 1)
        i = rng.integers(0, len(P), (400, len(P)))
        o['slope_change_err'] = float(np.std(np.median(aw[i], 1) / np.median(a0[i], 1)))
        for tag, w in (('bench', P.w0), ('gas', P.w)):
            v = float(np.median(np.abs(w)) / TS)
            tr = np.sign(w) * TS
            o[tag] = dict(v_um_ns=v * 1e3, W={k: score(w / v, tr)['all'][k] for k in ('s68', 'frac_in5', 'steep')},
                          hits={k: score(P.u_dream / v, tr)['all'][k] for k in ('s68', 'frac_in5', 'steep')})
        o['line_without_far_hits'] = dict(bench=robust[key]['dx4'], gas=robust[key]['dx4'] / (1 + o['slope_change']))
        out[key] = o
        print(f"{key:24s} n {o['n']} Dp {o['Dp_gas']:.4f} slope {100 * o['slope_change']:+.2f}+-{100 * o['slope_change_err']:.2f} % better "
              f"{100 * o['better_chi2']:.0f} % sumchi2 x{o['sum_chi2_ratio']:.3f} | " + ' | '.join(
                  f"{t}: W {o[t]['W']['s68']:.2f}/{100 * o[t]['W']['frac_in5']:.0f}/{o[t]['W']['steep']:+.2f} hits {o[t]['hits']['s68']:.2f}/"
                  f"{100 * o[t]['hits']['frac_in5']:.0f}/{o[t]['hits']['steep']:+.2f}" for t in ('bench', 'gas')) +
              f" | no far hits {o['line_without_far_hits']['bench']:.3f} -> {o['line_without_far_hits']['gas']:.3f}")
    json.dump(out, open(os.path.join(HERE, 'results', 'sps_gasdp.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
