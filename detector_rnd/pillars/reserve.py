"""Charge reserve: M3 efficiency against the median charge, from the HV scans (bench pass 1).  -> reserve.json"""
import sys, os, glob, re, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import bench
out = {}
for ch, det in (('A', 'mx17_3'), ('B', 'mx17_2'), ('C', 'mx17_6'), ('D', 'mx17_7')):
    R = []
    for f in sorted(glob.glob(bench.B + f'*/*/{det}/wft/bow_gate_table.parquet')):
        s = f[len(bench.B):]
        if 'hv_scan' not in s and 'resist_' not in s or '6-17' in s or '6-23' in s or (det == 'mx17_3' and 'saturday' not in s): continue
        k = {'mx17_6': 'det6_', 'mx17_7': 'det7_'}.get(det, 'resist_'); V = re.search(k + r'(\d+)V', s)
        if not V or ('drift_scan' in s): continue
        d = pd.read_parquet(f); d = d[(d.Chi2X < 1) & (d.Chi2Y < 1)]; m = (d.ref_mesh_x > (215 if det == 'mx17_7' else 45)) & (d.ref_mesh_x < 353) & (d.ref_mesh_y > 45) & (d.ref_mesh_y < 353); d = d[m]
        sp = d.spark.mean(); d = d[~d.spark]; e = ((d.x_p0 - d.ref_mesh_x).abs() < 5) & ((d.y_p0 - d.ref_mesh_y).abs() < 5); q = .5 * (d.x_q_sum + d.y_q_sum)[e]
        R.append((int(V.group(1)), len(d), float(e.mean()), float(q.median()), float(sp)))
    R.sort(); out[ch] = R; print(ch, ' '.join(f'{v}V:{e:.3f}(q {q:.0f}, veto {s:.2f})' for v, n, e, q, s in R))
json.dump(out, open('/media/ucla/work/pillars/reserve.json', 'w'))
