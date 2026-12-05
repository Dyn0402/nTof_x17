#!/usr/bin/env python
"""s00_fetch_hv.py -- copy run_config.json and every sub-run hv_monitor.csv of the Feb 2026 DREAM runs
105-143 from EOS (read-only) to $WORK_DATA/nTof_x17/gamma_flash/earlier/strip_feb/hv/run_N/<subrun>/.
Run with ~/.venvs/xrd/bin/python (XRootD bindings)."""
import os, sys
from XRootD import client
from XRootD.client.flags import DirListFlags
W = os.environ.get('WORK_DATA', '/media/ucla/work')
OUT = f'{W}/nTof_x17/gamma_flash/earlier/strip_feb/hv'
BASE = '/eos/experiment/ntof/data/x17/feb_beam/runs'
fs = client.FileSystem('root://eospublic.cern.ch')
runs = [int(a) for a in sys.argv[1:]] or list(range(105, 144))
cp = client.CopyProcess(); n = 0
for r in runs:
    d = f'{BASE}/run_{r}'
    st, ls = fs.dirlist(d, DirListFlags.STAT)
    if not st.ok:
        print('missing', d); continue
    for e in ls:
        if e.name == 'run_config.json':
            src, dst = f'{d}/{e.name}', f'{OUT}/run_{r}/run_config.json'
        elif e.statinfo.flags & 2:
            src, dst = f'{d}/{e.name}/hv_monitor.csv', f'{OUT}/run_{r}/{e.name}/hv_monitor.csv'
        else:
            continue
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cp.add_job('root://eospublic.cern.ch/' + src, dst, force=True); n += 1
cp.prepare(); st, res = cp.run()
print('jobs', n, 'failed', sum(not x['status'].ok for x in res))
