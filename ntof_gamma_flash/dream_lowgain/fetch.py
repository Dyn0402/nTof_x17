#!/usr/bin/env python
"""fetch.py -- copy the small parts of July-beam DREAM sub-runs from EOS to the ucla work disk.

For each sub-run it fetches decoded_root/*.root, hv_monitor.csv and the small files of
raw_daq_data (Tcm_Mx17_July.cfg, RunCtrl log, pedestal_run.txt, run_time.txt, *_ped.prg,
*_thr.prg). The large .fdf files are skipped. Copies are adler32-checked by eosget.py.
Files that already exist locally with the right size are skipped.

Run with the venv that has the XRootD bindings (it needs no numpy):
    ~/.venvs/xrd/bin/python fetch.py run_6 scan_drift800_resistdrop0 scan_drift800_resistdrop100 ...
    ~/.venvs/xrd/bin/python fetch.py run_6 ALL          # every sub-run of the run
    ~/.venvs/xrd/bin/python fetch.py run_3 ALL --no-root   # only hv/cfg files

Destination: $WORK_DATA/nTof_x17/gamma_flash/dream_lowgain/<run>/<subrun>/
(WORK_DATA falls back to /media/ucla/work).
"""
import os
import subprocess
import sys

from XRootD import client
from XRootD.client.flags import DirListFlags

EOS_RUNS = '/eos/experiment/ntof/data/x17/july_beam/runs'
WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
DEST = os.path.join(WORK, 'nTof_x17/gamma_flash/dream_lowgain')
HERE = os.path.dirname(os.path.abspath(__file__))
EOSGET = os.path.join(HERE, '..', 'eosget.py')

fs = client.FileSystem('root://eospublic.cern.ch')


def ls(d):
    st, listing = fs.dirlist(d, DirListFlags.STAT)
    if not st.ok:
        return []
    return [(e.name, e.statinfo.size, bool(e.statinfo.flags & 2)) for e in listing]


def wanted(name, no_root):
    if name.endswith('.root'):
        return not no_root
    small = ('.cfg', '.log', '.txt', '_ped.prg', '_thr.prg', '.csv', '.json')
    return name.endswith(small)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    no_root = '--no-root' in sys.argv
    run, subs = args[0], args[1:]
    rdir = f'{EOS_RUNS}/{run}'
    top = ls(rdir)
    if subs == ['ALL']:
        subs = sorted(n for n, s, d in top if d)
    pairs = []
    for n, s, d in top:
        if not d and wanted(n, True):
            pairs.append((f'{rdir}/{n}', os.path.join(DEST, run, n), s))
    for sub in subs:
        sdir = f'{rdir}/{sub}'
        for n, s, d in ls(sdir):
            if d and n in ('decoded_root', 'raw_daq_data'):
                for n2, s2, d2 in ls(f'{sdir}/{n}'):
                    if not d2 and wanted(n2, no_root) and s2 > 0:
                        pairs.append((f'{sdir}/{n}/{n2}', os.path.join(DEST, run, sub, n, n2), s2))
            elif not d and wanted(n, no_root):
                pairs.append((f'{sdir}/{n}', os.path.join(DEST, run, sub, n), s))
    todo = [(a, b) for a, b, s in pairs if not (os.path.exists(b) and os.path.getsize(b) == s)]
    print(f'{run}: {len(pairs)} files, {len(todo)} to copy')
    py = sys.executable
    for i in range(0, len(todo), 40):
        chunk = todo[i:i + 40]
        flat = [x for ab in chunk for x in ab]
        subprocess.run([py, EOSGET] + flat, check=True)


if __name__ == '__main__':
    main()
