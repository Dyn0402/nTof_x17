#!/usr/bin/env python3
"""fetch_s4.py -- copy the pass-1 S4 caches (near-vertical and inclined track waveforms) of chambers B, C, D and E from EOS
to $SHARING_WORK/s4/<det>/ over xrootd (adler32 checked).  Run with ~/.venvs/xrd/bin/python and a Kerberos ticket.
Chamber A uses the two caches of the gap study (../README.md, "How to run")."""
import os
import sys

from XRootD import client

WORK = os.environ.get('SHARING_WORK') or os.path.join(os.environ.get('WORK_DATA', os.path.expanduser('~/x17_local')),
                                                      'nTof_x17', 'paper1_gap_sharing')
URL = 'root://eospublic.cern.ch'
CB = '/eos/experiment/ntof/data/x17/cosmic_bench/x17rerun/s4_inputs/Analysis'
ROWS = {'det2': 'mx17_det2_det3_overnight_6-22-26/longer_run/mx17_2', 'det4': 'mx17_det4_day_6-24-26/long_run/mx17_4',
        'det6': 'mx17_det6_det7_overnight_6-26-26/long_run/mx17_6', 'det7': 'mx17_det6_det7_overnight_6-26-26/long_run/mx17_7'}
cp = client.CopyProcess()
for k, r in ROWS.items():
    os.makedirs(f'{WORK}/s4/{k}', exist_ok=True)
    for n in ('headon.pkl', 'incl.pkl'):
        cp.add_job(f'{URL}/{CB}/{r}/s4/{n}', f'{WORK}/s4/{k}/{n}', force=True, checksummode='end', checksumtype='adler32')
cp.prepare()
st, res = cp.run()
bad = [r for r in res if not r['status'].ok]
print(st, 'failed', len(bad))
sys.exit(1 if bad else 0)
