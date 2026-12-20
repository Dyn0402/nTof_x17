#!/usr/bin/env python3
"""gate_step3.py -- pass-2 stage 3 against pass 1: every sub-run present, y guard, late gated tracks run by run.

    gate_step3.py --new $WORK_DATA/ntof_pass2/d239/stage3_vt --old $WORK_DATA/ntof_pass1/stage3_r2_vt --out results/gate_step3.csv
Both are unmapped v(t) views, so the same cuts apply: |tan| < 0.5 gate, no quality flags.
"""
import argparse, glob, json, os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd


def one(x):
    f, d, lab = x
    t = pd.read_parquet(f'{d}/{f}', columns=['run', 'arm', 't_since_flash_ns', 'gated'])
    t = t[t.gated.fillna(False).astype(bool)]; ms = t.t_since_flash_ns / 1e6
    t['cls'] = ms.map(lambda v: 'late' if v >= 20 else ('untimed' if v != v else 'early'))
    return t.groupby(['run', 'arm', 'cls']).size().rename('n').reset_index().assign(src=lab)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--new', required=True); ap.add_argument('--old', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); N, O = ({os.path.basename(f) for f in glob.glob(d + '/*.parquet')} for d in (a.new, a.old))
    print(f'tables new {len(N)} old {len(O)}; only new {sorted(N - O)[:5]}; only old {sorted(O - N)[:5]}')
    g = {}
    for f in N:
        y = json.load(open(f'{a.new}/{f[:-8]}.meta.json')).get('y_guard', {}); v = y.get('verdict', 'missing') if isinstance(y, dict) else str(y); g[v] = g.get(v, 0) + 1
    print('y guard', g)
    with ProcessPoolExecutor(4) as ex:
        d = pd.concat(ex.map(one, [(f, p, l) for f in sorted(N & O) for p, l in ((a.new, 'new'), (a.old, 'old'))], chunksize=16))
    w = d.pivot_table(index=['cls', 'run', 'arm'], columns='src', values='n', aggfunc='sum', fill_value=0).reset_index(); w['ratio'] = w.new / w.old
    w.to_csv(a.out, index=False); print(w.groupby(['cls', 'arm'])[['new', 'old']].sum().assign(ratio=lambda q: q.new / q.old).round(4).to_string())
    L = w[(w.cls == 'late') & (w.arm != 'B')]; low = L[L.new < L.old]
    print(f'late: {len(L)} run x chamber, {len(low)} below pass 1'); print(low.sort_values('ratio').to_string(index=False))


if __name__ == '__main__':
    main()
