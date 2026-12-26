#!/usr/bin/env python3
"""trigger_times.py OUT -- one small parquet per beam sub-run (event_id, t_since_flash_ns) for ntof_reco.py --window-ms.

The time is the one stage 3 writes into the track tables (trigtime, n_TOF clock).  Where that is missing, it is the time of the r4 trigger
list for triggers inside a bunch (run_104/stat090_0016), which r4 fills into the tables."""
import glob, os, sys
import numpy as np, pandas as pd
WD = os.environ.get('WORK_DATA', '/media/ucla/work')
TT, TR = f'{WD}/ntof_pass1/context_r2/trigtime', f'{WD}/ntof_pass2/triggers'


def table(stem):
    """stem = run_<r>_<sub>"""
    f, g = f'{TT}/trigtime_{stem}.parquet', f'{TR}/triggers_{stem}.parquet'
    r = pd.read_parquet(g, columns=['event_id', 't_since_flash_ns', 'in_bunch', 'is_flash'])
    t = np.where(r.in_bunch.fillna(False).astype(bool), r.t_since_flash_ns.astype(float), np.nan)
    fl = r.is_flash.fillna(False).astype(bool).to_numpy()
    if os.path.exists(f):
        q = pd.read_parquet(f, columns=['eventId', 't_pred_ns', 'is_flash']).drop_duplicates('eventId').set_index('eventId').reindex(r.event_id)
        p = q.t_pred_ns.to_numpy(float); t = np.where(np.isfinite(p), p, t); fl = np.where(np.isfinite(p), (q.is_flash == 1).to_numpy(), fl)
    return pd.DataFrame(dict(event_id=r.event_id.astype('int64'), t_since_flash_ns=np.where(fl, np.nan, t)))


if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    for g in sorted(glob.glob(TR + '/triggers_run_*.parquet')):
        s = os.path.basename(g)[len('triggers_'):-8]; table(s).to_parquet(f'{out}/times_{s}.parquet', index=False)
