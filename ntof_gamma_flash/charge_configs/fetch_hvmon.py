#!/usr/bin/env python
"""fetch_hvmon.py -- copy hv_monitor.csv of every sub-run of run_N (N = 1..162, run_67_recon) from EOS.
Run with ~/.venvs/xrd/bin/python.  Skips files already present.  Sub-runs without the file fail quietly."""
import os, sys
from XRootD import client
from XRootD.client.flags import DirListFlags, StatInfoFlags
ROOT = '/eos/experiment/ntof/data/x17/july_beam/runs'
DST = '/media/ucla/work/nTof_x17/gamma_flash/hvmon'
fs = client.FileSystem('root://eospublic.cern.ch')
lo, hi = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1, 162)
runs = [f'run_{i}' for i in range(lo, hi + 1)] + (['run_67_recon'] if hi >= 162 else [])
jobs = []
for r in runs:
    st, lst = fs.dirlist(f'{ROOT}/{r}', DirListFlags.STAT)
    if not st.ok:
        print('no', r, st.message); continue
    for e in lst:
        if e.statinfo.flags & StatInfoFlags.IS_DIR:
            d = f'{DST}/{r}/{e.name}/hv_monitor.csv'
            if not os.path.exists(d):
                jobs.append((f'{ROOT}/{r}/{e.name}/hv_monitor.csv', d))
        elif e.name in ('hv_monitor.csv',):
            d = f'{DST}/{r}/hv_monitor.csv'
            if not os.path.exists(d): jobs.append((f'{ROOT}/{r}/{e.name}', d))
print('jobs', len(jobs), flush=True)
ok = bad = 0
for i in range(0, len(jobs), 100):
    cp = client.CopyProcess()
    for s, d in jobs[i:i+100]:
        os.makedirs(os.path.dirname(d), exist_ok=True)
        cp.add_job('root://eospublic.cern.ch/' + s, d, checksummode='end2end', checksumtype='adler32', force=True)
    cp.prepare(); st, res = cp.run()
    for r in res:
        if r['status'].ok: ok += 1
        else: bad += 1
    print(i, ok, bad, flush=True)
# remove empties left by failed copies
for s, d in jobs:
    if os.path.exists(d) and os.path.getsize(d) == 0: os.remove(d)
print('done ok', ok, 'bad', bad)
