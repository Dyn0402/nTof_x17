#!/usr/bin/env python
"""fetch_hvmon.py CAMPAIGN -- copy hv_monitor.csv of every sub-run and run_config.json of every run of the
February (feb_beam) or May (may_beam) 2026 test from EOS to $WORK_DATA/nTof_x17/gamma_flash/earlier/hv_current/hvmon/<campaign>/.
Run with ~/.venvs/xrd/bin/python.  Small files only (tens of kB each); adler32-checked; skips files already present."""
import os, sys
from XRootD import client
from XRootD.client.flags import DirListFlags, StatInfoFlags
camp = sys.argv[1]                      # feb_beam | may_beam
ROOT = f'/eos/experiment/ntof/data/x17/{camp}/runs'
WD = os.environ.get('WORK_DATA', '/media/ucla/work')
DST = f'{WD}/nTof_x17/gamma_flash/earlier/hv_current/hvmon/{camp}'
fs = client.FileSystem('root://eospublic.cern.ch')
st, top = fs.dirlist(ROOT, DirListFlags.STAT)
jobs = []
for e in top:
    if e.name == 'run_table.csv':
        jobs.append((f'{ROOT}/{e.name}', f'{DST}/run_table.csv')); continue
    if not e.name.startswith('run_') or not (e.statinfo.flags & StatInfoFlags.IS_DIR): continue
    r = e.name
    st, lst = fs.dirlist(f'{ROOT}/{r}', DirListFlags.STAT)
    if not st.ok: print('no', r, st.message); continue
    for s in lst:
        if s.statinfo.flags & StatInfoFlags.IS_DIR:
            st2, l2 = fs.dirlist(f'{ROOT}/{r}/{s.name}', DirListFlags.STAT)
            if st2.ok and any(x.name == 'hv_monitor.csv' for x in l2):
                jobs.append((f'{ROOT}/{r}/{s.name}/hv_monitor.csv', f'{DST}/{r}/{s.name}/hv_monitor.csv'))
        elif s.name in ('run_config.json', 'hv_monitor.csv'):
            jobs.append((f'{ROOT}/{r}/{s.name}', f'{DST}/{r}/{s.name}'))
jobs = [j for j in jobs if not os.path.exists(j[1])]
print('jobs', len(jobs), flush=True)
ok = bad = 0
for i in range(0, len(jobs), 100):
    cp = client.CopyProcess()
    for s, d in jobs[i:i + 100]:
        os.makedirs(os.path.dirname(d), exist_ok=True)
        cp.add_job('root://eospublic.cern.ch/' + s, d, checksummode='end2end', checksumtype='adler32', force=True)
    cp.prepare(); st, res = cp.run()
    for r in res:
        if r['status'].ok: ok += 1
        else: bad += 1; print('FAIL', r['status'].message)
    print(i, ok, bad, flush=True)
for s, d in jobs:
    if os.path.exists(d) and os.path.getsize(d) == 0: os.remove(d)
print('done ok', ok, 'bad', bad)
