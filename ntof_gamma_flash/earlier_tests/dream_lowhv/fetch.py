#!/usr/bin/env python
"""fetch.py -- copy selected Feb/May 2026 DREAM sub-runs from EOS to the ucla work disk.

For each sub-run it fetches decoded_root/*_<FEU>.root for the chosen FEUs, hv_monitor.csv and the
small files of raw_daq_data (cfg, logs, *_ped.prg, *_thr.prg). The .fdf files are skipped.
The run-level run_config.json is fetched too. Copies are adler32-checked by ../../eosget.py.
Files that already exist locally with the right size are skipped.

Run with the venv that has the XRootD bindings (it needs no numpy):
    ~/.venvs/xrd/bin/python fetch.py feb run_139 resist_490V_drift_1000V ... [--feus 4,5]
    ~/.venvs/xrd/bin/python fetch.py feb run_139 LIST          # list sub-runs only
    ~/.venvs/xrd/bin/python fetch.py feb run_139 ALL --no-root # only hv/cfg files
    ~/.venvs/xrd/bin/python fetch.py feb run_139 'GLOB:resist_4*_drift_1000V'
    ~/.venvs/xrd/bin/python fetch.py feb run_38 ALL --hits      # hits_root instead of decoded_root

Destination: $WORK_DATA/nTof_x17/gamma_flash/earlier/dream_lowhv/<campaign>/<run>/<subrun>/
"""
import fnmatch
import os
import subprocess
import sys

from XRootD import client
from XRootD.client.flags import DirListFlags

EOS = {'feb': '/eos/experiment/ntof/data/x17/feb_beam/runs',
       'may': '/eos/experiment/ntof/data/x17/may_beam/runs'}
WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
DEST = os.path.join(WORK, 'nTof_x17/gamma_flash/earlier/dream_lowhv')
HERE = os.path.dirname(os.path.abspath(__file__))
EOSGET = os.path.join(HERE, '..', '..', 'eosget.py')

fs = client.FileSystem('root://eospublic.cern.ch')


def ls(d):
    st, listing = fs.dirlist(d, DirListFlags.STAT)
    if not st.ok:
        return []
    return [(e.name, e.statinfo.size, bool(e.statinfo.flags & 2)) for e in listing]


def wanted(name, no_root, feus):
    if name.endswith('.root'):
        if no_root:
            return False
        return any(name.endswith((f'_{f:02d}.root', f'_{f:02d}_hits.root')) for f in feus)
    small = ('.cfg', '.log', '.txt', '_ped.prg', '_thr.prg', '.csv', '.json')
    return name.endswith(small)


def main():
    feus = [4, 5]
    argv = sys.argv[1:]
    if '--feus' in argv:
        i = argv.index('--feus')
        feus = [int(x) for x in argv[i + 1].split(',')]
        del argv[i:i + 2]
    no_root = '--no-root' in argv
    hits = '--hits' in argv   # fetch hits_root/*_hits.root instead of decoded_root
    args = [a for a in argv if not a.startswith('--')]
    camp, run, subs = args[0], args[1], args[2:]
    rdir = f'{EOS[camp]}/{run}'
    top = ls(rdir)
    alls = sorted(n for n, s, d in top if d)
    if subs == ['LIST']:
        for n, s, d in sorted(top):
            print(f'{s:14d} {"d" if d else "-"} {n}')
        return
    if subs == ['ALL']:
        subs = alls
    sel = []
    for s in subs:
        if s.startswith('GLOB:'):
            sel += [a for a in alls if fnmatch.fnmatch(a, s[5:])]
        else:
            sel.append(s)
    pairs = []
    for n, s, d in top:
        if not d and n.endswith(('.json', '.csv', '.txt')):
            pairs.append((f'{rdir}/{n}', os.path.join(DEST, camp, run, n), s))
    for sub in sel:
        sdir = f'{rdir}/{sub}'
        for n, s, d in ls(sdir):
            if d and n in (('hits_root', 'raw_daq_data') if hits else ('decoded_root', 'raw_daq_data')):
                for n2, s2, d2 in ls(f'{sdir}/{n}'):
                    if not d2 and wanted(n2, no_root, feus) and s2 > 0:
                        pairs.append((f'{sdir}/{n}/{n2}', os.path.join(DEST, camp, run, sub, n, n2), s2))
            elif not d and wanted(n, no_root, feus):
                pairs.append((f'{sdir}/{n}', os.path.join(DEST, camp, run, sub, n), s))
    todo = [(a, b) for a, b, s in pairs if not (os.path.exists(b) and os.path.getsize(b) == s)]
    tot = sum(s for a, b, s in pairs if (a, b) in set(todo))
    print(f'{camp}/{run}: {len(sel)} sub-runs, {len(pairs)} files, {len(todo)} to copy ({tot / 1e6:.0f} MB)')
    py = sys.executable
    for i in range(0, len(todo), 40):
        chunk = todo[i:i + 40]
        flat = [x for ab in chunk for x in ab]
        subprocess.run([py, EOSGET] + flat, check=True)


if __name__ == '__main__':
    main()
