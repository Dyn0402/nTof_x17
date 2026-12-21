"""H2c (Run 2, det3) with the same geometric correction the 11-24 map gives W (tan_map1 - tan_W per plane), indicative."""
import glob, numpy as np, pandas as pd
H = pd.concat([pd.read_parquet(f, columns=['event_id', 'view', 'tan_ref', 'tan_W', 'tan_h2c_dream'])
               for f in sorted(glob.glob('/home/dylan/.claude/jobs/041bfb1e/tmp/audit/tiers_sps/h2c/*.parquet'))])
E = pd.read_parquet('/media/ucla/work/claude-jobs/d006ab29/map1/mx17_det3_p2_det1_overnight_6-27-26/long_run_p2_det1_sanity_check/mx17_3/events.parquet')
def score(tan, ref):
    d = np.degrees(np.arctan(tan) - np.arctan(ref)); n = len(d); d = d[np.isfinite(d)]
    k = np.abs(d) <= 5; m = np.median(d[k]); return np.percentile(np.abs(d[k] - m), 68), k.sum() / n
for v in 'xy':
    t = H[H.view == v].merge(E[['event_id', f'{v}_tan_theta']], on='event_id', how='left')
    corr = (t[f'{v}_tan_theta'] - t.tan_W).to_numpy()
    for lab, tan in (('H2c', t.tan_h2c_dream.to_numpy()), ('H2c + map corr', t.tan_h2c_dream.to_numpy() + corr),
                     ('W', t.tan_W.to_numpy()), ('W map1', t[f'{v}_tan_theta'].to_numpy())):
        s, f = score(tan, t.tan_ref.to_numpy()); print(f'{v} n {len(t)} {lab:16s} s68 {s:.3f} in5 {f:.3f}')
