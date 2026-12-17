#!/usr/bin/env python3
"""rerun_w486.py --w486 DIR --w550 DIR -- item 5 again with the resistive strips as built (486 um on 780 um, locked 2026-12-16).

The head-on arms of fc_headon_grid.py bound the X across-strip RC spread by the strip box b^2 = w^2/12. The arms in
results/fc_headon.json ran with w = 0.55 mm on the code of 2026-10-27. The rerun (condor 4883146, code 646a530) has
two arms on SPS det4 run_71 at the three fields:
  w486: X and Y, w = 0.486 mm;   w550: X only, w = 0.55 mm on the same code (so the box effect is separated from the code drift).
Y does not use the box; w550 is paired with w486's Y. Writes results/fc_headon_w486.json and prints old / w550 / w486.
"""
import argparse, json, os
import numpy as np
from analyse_fc_headon import load, analyse

HERE = os.path.dirname(os.path.abspath(__file__))
TAGS = ['sps_raw700', 'sps_raw450', 'sps_raw275']
KEYS = [('prod', 's0_x'), ('prod', 's0_y'), ('prod_c', 's0'), ('free', 's0_x'), ('free', 's0_y'), ('free', 'd_x'), ('free', 'dp_x'), ('free', 'dp_y'),
        ('c_s', 's0'), ('c_sdp', 's0'), ('c_all', 's0'), ('c_all', 'd')]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--w486', required=True); ap.add_argument('--w550', required=True)
    ap.add_argument('--nboot', type=int, default=300)
    a = ap.parse_args()
    old = json.load(open(os.path.join(HERE, 'results', 'fc_headon.json')))
    res = {}
    for tag in TAGS:
        N = load(a.w486, tag); O = load(a.w550, tag)
        O['y'] = N['y']
        rn, ro = analyse(N, a.nboot), analyse(O, a.nboot)
        res[tag] = dict(w486=rn, w550_newcode=ro)
        print(f'== {tag}: n x {rn["n_x"]}, y {rn["n_y"]}')
        print(f'   {"quantity":16s} {"old (0.55, Oct)":>16s} {"0.55, new code":>16s} {"0.486":>16s}')
        for m, k in KEYS:
            vals = [old.get(tag, {}).get('models', {}).get(m, {}).get(k), ro['models'][m][k], rn['models'][m][k]]
            print(f'   {m + " " + k:16s} ' + ' '.join(f'{v:16.4g}' if v is not None else f'{"-":>16s}' for v in vals))
        for d in ('free_y_minus_x', 'prod_y_minus_x', 'free_dpx_minus_dpy'):
            vals = [old.get(tag, {}).get('diffs', {}).get(d), ro['diffs'][d], rn['diffs'][d]]
            print(f'   {d:16s} ' + ' '.join(f'{v["mean"]:+9.4f}±{v["err"]:.4f}' if v else f'{"-":>16s}' for v in vals))
        print(f'   c_all s0 err: old {old.get(tag, {}).get("boot_err", {}).get("c_all_s0", float("nan")):.4f}  new {rn["boot_err"]["c_all_s0"]:.4f}'
              f'   dchi X term vs prod (rel %): w550 {ro["models"]["prod"]["dchi_rel_pct"]:.3f}  w486 {rn["models"]["prod"]["dchi_rel_pct"]:.3f}')
    for t in res.values():
        for r in t.values():
            r.pop('prof', None)
    json.dump(res, open(os.path.join(HERE, 'results', 'fc_headon_w486.json'), 'w'), indent=1,
              default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))


if __name__ == '__main__':
    main()
