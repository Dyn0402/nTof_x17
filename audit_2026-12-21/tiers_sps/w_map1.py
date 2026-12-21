"""Rescore W of the tiers table (Run 2, det3) with the 11-24 per-mounting map angles (map1) on the same planes."""
import glob, numpy as np, pandas as pd, sys
T = pd.concat([pd.read_parquet(f, columns=['event_id','view','tan_ref','tan_W','w_W','u_dream']) for f in
               sorted(glob.glob('/media/ucla/work/paper2_hits/eos_tables/tiers_p2_det3_p*of12.parquet'))])
E = pd.read_parquet('/media/ucla/work/claude-jobs/d006ab29/map1/mx17_det3_p2_det1_overnight_6-27-26/long_run_p2_det1_sanity_check/mx17_3/events.parquet')
def score(tan, ref):
    d = np.degrees(np.arctan(tan) - np.arctan(ref)); d = d[np.isfinite(d)]
    k = np.abs(d) <= 5; m = np.median(d[k])
    return dict(n=len(d), s68=np.percentile(np.abs(d[k]-m), 68), in5=k.mean(), steep=np.nan)
for v in 'xy':
    t = T[T.view == v].merge(E[['event_id', f'{v}_tan_theta', f'{v}_tan_pass1', f'map_used_{v}', f'{v}_w']], on='event_id', how='left')
    t = t.drop_duplicates('event_id')
    print(v, 'planes', len(t), 'matched', t[f'{v}_tan_theta'].notna().sum(), 'map used', t[f'map_used_{v}'].fillna(False).astype(bool).mean())
    print('  corr tan_W vs tan_pass1', np.corrcoef(t.tan_W[t[f'{v}_tan_pass1'].notna()], t[f'{v}_tan_pass1'].dropna())[0,1],
          ' median |diff|', np.nanmedian(np.abs(t.tan_W - t[f'{v}_tan_pass1'])))
    for lab, col in (('tiers tan_W', 'tan_W'), ('pass1 (bow block)', f'{v}_tan_pass1'), ('map1', f'{v}_tan_theta')):
        ok = t[col].notna()
        print(f'  {lab:20s}', {k: round(float(x), 3) for k, x in score(t[col][ok].values, t.tan_ref[ok].values).items() if k != 'steep'})

# indicative: give the hit line the same geometric correction (map1 minus the uncorrected W angle), H0 as tiers.cv_fit
sys.path.insert(0, '/home/dylan/PycharmProjects/nTof_x17/papers/paper2/hits_daq')
import tiers as TI
print('--- H0 with and without the map correction (indicative)')
for v in 'xy':
    t = T[T.view == v].reset_index(drop=True).merge(E[['event_id', f'{v}_tan_theta']], on='event_id', how='left')
    h0 = TI.cv_fit(t.u_dream.to_numpy(), t.tan_ref.to_numpy(), t.event_id.to_numpy(), 'H0')
    corr = (t[f'{v}_tan_theta'] - t.tan_W).to_numpy()
    for lab, tan in (('H0', h0), ('H0 + map corr', h0 + corr)):
        s = score(tan, t.tan_ref.to_numpy()); print(f'  {v} {lab:15s} s68 {s["s68"]:.3f} in5 {s["in5"]:.3f}')
