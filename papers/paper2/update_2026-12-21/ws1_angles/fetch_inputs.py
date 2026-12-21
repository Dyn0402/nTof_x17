#!/usr/bin/env python3
"""fetch_inputs.py -- copy the inputs of the fleet figure (hits_arm.py) from EOS to $WORK_DATA/paper2_update/ws1/.

Run with the XRootD venv:  ~/.venvs/xrd/bin/python fetch_inputs.py
  hits/<key>.pkl      Analysis_rr1/<rel>/cache/event_results_veto50.pkl   (H0, the rr1 hit chain)
  rays/<key>.parquet  x17rerun/paper1_eff/budget/<rel>/rays_<det>.parquet  (effbudget rays, efficiency)
  frames/<key>.parquet x17rerun/paper1_floor/frames/<key>.parquet          (the §8 floor frames, 2026-10-31)
Copies are verified with adler32 against the EOS source.
"""
import os
from XRootD import client

B = 'root://eospublic.cern.ch//eos/experiment/ntof/data/x17/cosmic_bench'
OUT = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws1')
REL = {'o22_long_det2': 'mx17_det2_det3_overnight_6-22-26/longer_run/mx17_2',
       'sat_det3': 'mx17_det3_saturday_scan_6-27-26/long_run_resist_490V_drift_1000V/mx17_3',
       'g_det4': 'mx17_det4_day_6-24-26/long_run/mx17_4',
       'g_det6_long': 'mx17_det6_det7_overnight_6-26-26/long_run/mx17_6',
       'g_det7_long': 'mx17_det6_det7_overnight_6-26-26/long_run/mx17_7'}
p = client.CopyProcess()
for k, rel in REL.items():
    det = 'det' + rel[-1]
    for sub, src in (('hits', f'{B}/Analysis_rr1/{rel}/cache/event_results_veto50.pkl'),
                     ('rays', f'{B}/x17rerun/paper1_eff/budget/{rel}/rays_{det}.parquet'),
                     ('frames', f'{B}/x17rerun/paper1_floor/frames/{k}.parquet')):
        ext = '.pkl' if sub == 'hits' else '.parquet'
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
        p.add_job(src, os.path.join(OUT, sub, k + ext), force=True, checksummode='end2end', checksumtype='adler32',
                  checksumpreset='', parallelchunks=4)
p.prepare()
st, res = p.run()
bad = [r for r in res if not r['status'].ok]
print(st.message, 'jobs', len(res), 'failed', len(bad))
for r in bad:
    print(r['status'].message)
raise SystemExit(1 if bad or not st.ok else 0)
