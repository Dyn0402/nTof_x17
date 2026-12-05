#!/usr/bin/env python
"""fetch.py -- copy parts of the Nov-Dec 2025 n_TOF DREAM test from EOS to the ucla work disk.

Run with the XRootD venv (no numpy needed):
    ~/.venvs/xrd/bin/python fetch.py small                 # every cfg_cpy / log / cfg / prg of every run + pedestals
    ~/.venvs/xrd/bin/python fetch.py run_80 [run_84 ...]   # the .fdf files of these runs (first file pair only)
    ~/.venvs/xrd/bin/python fetch.py run_84:0,3,6          # the .fdf of sub-files 000, 003, 006
    ~/.venvs/xrd/bin/python fetch.py run_84:all

Destination: $WORK_DATA/nTof_x17/gamma_flash/earlier/nov25/raw/<run>/
Copies are adler32-checked by ../../eosget.py; existing files with the right size are skipped.
"""
import os
import re
import subprocess
import sys

from XRootD import client
from XRootD.client.flags import DirListFlags

EOS = '/eos/experiment/ntof/data/x17/ntof_x17_nov_25'
WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
DEST = os.path.join(WORK, 'nTof_x17/gamma_flash/earlier/nov25/raw')
HERE = os.path.dirname(os.path.abspath(__file__))
EOSGET = os.path.join(HERE, '..', '..', 'eosget.py')
fs = client.FileSystem('root://eospublic.cern.ch')


def ls(d):
    st, listing = fs.dirlist(d, DirListFlags.STAT)
    if not st.ok:
        return []
    return [(e.name, e.statinfo.size, bool(e.statinfo.flags & 2)) for e in listing]


def get(pairs):
    todo = []
    for src, dst, size in pairs:
        if os.path.exists(dst) and os.path.getsize(dst) == size:
            continue
        todo += [src, dst]
    if todo:
        print(f'fetching {len(todo)//2} files')
        subprocess.run([sys.executable, EOSGET] + todo, check=True)


def main():
    pairs = []
    for arg in sys.argv[1:]:
        if arg == 'small':
            for n, s, d in ls(f'{EOS}/dream_config'):
                if not d:
                    pairs.append((f'{EOS}/dream_config/{n}', os.path.join(DEST, 'dream_config', n), s))
            for run, s, d in ls(f'{EOS}/dream_run'):
                if not d:
                    continue
                for n, s2, d2 in ls(f'{EOS}/dream_run/{run}'):
                    if d2:
                        continue
                    if n.endswith('.fdf') or n.endswith('.aux'):
                        continue
                    pairs.append((f'{EOS}/dream_run/{run}/{n}', os.path.join(DEST, run, n), s2))
            continue
        run, _, sel = arg.partition(':')
        files = sorted((n, s) for n, s, d in ls(f'{EOS}/dream_run/{run}') if n.endswith('.fdf'))
        idx = sorted({int(m.group(1)) for n, _ in files for m in [re.search(r'_(\d{3})_\d\d\.fdf$', n)] if m})
        if sel == 'all':
            keep = idx
        elif sel:
            keep = [int(x) for x in sel.split(',')]
        else:
            keep = idx[:1]
        for n, s in files:
            m = re.search(r'_(\d{3})_\d\d\.fdf$', n)
            if m and int(m.group(1)) in keep:
                pairs.append((f'{EOS}/dream_run/{run}/{n}', os.path.join(DEST, run, n), s))
    get(pairs)


if __name__ == '__main__':
    main()
