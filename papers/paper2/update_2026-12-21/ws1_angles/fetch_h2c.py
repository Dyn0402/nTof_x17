#!/usr/bin/env python3
"""fetch_h2c.py -- copy the chamber-A H2c per-plane tables (Runs 1, 2) from EOS x17rerun/hits_daq/results to
$WORK_DATA/paper2_update/ws1/h2c/, adler32-verified.  Run with ~/.venvs/xrd/bin/python."""
import os
from XRootD import client

SRC = '/eos/experiment/ntof/data/x17/cosmic_bench/x17rerun/hits_daq/results'
OUT = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws1', 'h2c')
os.makedirs(OUT, exist_ok=True)
fs = client.FileSystem('root://eospublic.cern.ch')
st, ls = fs.dirlist(SRC)
p = client.CopyProcess()
n = 0
for e in ls:
    if e.name.startswith(('h2c_sat_det3_', 'h2c_p2_det3_')):
        p.add_job(f'root://eospublic.cern.ch/{SRC}/{e.name}', os.path.join(OUT, e.name), force=True,
                  checksummode='end2end', checksumtype='adler32')
        n += 1
p.prepare()
st, res = p.run()
bad = [r for r in res if not r['status'].ok]
print(st.message, 'files', n, 'failed', len(bad))
raise SystemExit(1 if bad or not st.ok else 0)
