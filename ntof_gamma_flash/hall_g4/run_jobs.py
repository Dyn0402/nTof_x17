#!/usr/bin/env python3
"""Run the hall_g4 production as a queue of independent jobs (resumable).

Each job: one source class, a slice [first, first+n) of its primaries, one
geometry config and one physics list. Output: RUNS/<tag>/<class>_<first>.{rec,json,log}.
At most --max-par jobs run at once; when the machine load (1-min average) is
above --busy, at most --busy-par.

    python run_jobs.py --plan prod      # see PLANS below
"""
from __future__ import annotations

import argparse
import zlib
import json
import os
import subprocess
import time
from pathlib import Path

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/hall_g4'
EXE = WORK / 'build/hall_g4'
G4LIB = Path.home() / 'Software/geant4-11.4.3/lib'


def n_kept(cls: str) -> int:
    return json.load(open(WORK / 'source/source_summary.json'))['classes'][cls]['n_kept']


def jobs_for(tag, config, physics, classes, chunk, frac=1.0, extra=()):
    out = []
    for cls in classes:
        N = int(n_kept(cls) * frac)
        for first in range(0, N, chunk):
            out.append(dict(tag=tag, config=config, physics=physics, cls=cls, first=first,
                            n=min(chunk, N - first), extra=list(extra)))
    return out


def interleave(lists):
    out, i = [], 0
    while any(lists):
        for L in lists:
            if L:
                out.append(L.pop(0))
    return out


PLANS = {
    # reference: our geometry (pipe ends 0.5 m below and restarts 0.5 m above the station), Shielding
    'prod': lambda: interleave([
        jobs_for('ours_shielding', 'ours', 'Shielding', ['g0', 'g1', 'n0', 'n1', 'n2'], 50000),
        jobs_for('ours_shielding', 'ours', 'Shielding', ['n4'], 20000),
        jobs_for('ours_shielding', 'ours', 'Shielding', ['n3'], 30000),
    ]),
    # aperture-only sampling (r_disk < 3.5 cm): the prod run shows that the field at the chambers comes
    # entirely from rays entering the aperture (> 99.5 %), so the statistics go there
    'aperture': lambda: interleave([
        jobs_for('ours_shielding', 'ours', 'Shielding', ['ag', 'a2'], 50000),
        jobs_for('ours_shielding', 'ours', 'Shielding', ['a4'], 15000, 0.5),
        jobs_for('ours_shielding', 'ours', 'Shielding', ['a3'], 30000, 0.5),
    ]),
    # n_TOF's standard line (windows at 19.23 and 20.76 m) for the Weiss comparison, and no pipe in the hall
    'variants': lambda: interleave([
        jobs_for('ntof_shielding', 'ntof', 'Shielding', ['a4'], 15000, 0.1),
        jobs_for('ntof_shielding', 'ntof', 'Shielding', ['a3', 'a2', 'ag'], 30000, 0.1),
        jobs_for('nopipe_shielding', 'nopipe', 'Shielding', ['a4'], 15000, 0.1),
        jobs_for('nopipe_shielding', 'nopipe', 'Shielding', ['a3', 'a2', 'ag'], 30000, 0.1),
    ]),
    # hadronic-model systematic above 20 MeV
    'physics': lambda: interleave([
        jobs_for('ours_inclxx', 'ours', 'QGSP_INCLXX_HP', ['a4'], 15000, 0.1),
        jobs_for('ours_inclxx', 'ours', 'QGSP_INCLXX_HP', ['a3'], 30000, 0.1),
    ]),
    'test': lambda: jobs_for('test', 'ours', 'Shielding', ['n2'], 500, 0.003),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', required=True, choices=sorted(PLANS))
    ap.add_argument('--max-par', type=int, default=8)
    ap.add_argument('--busy', type=float, default=6.0)
    ap.add_argument('--busy-par', type=int, default=4)
    a = ap.parse_args()
    queue = PLANS[a.plan]()
    env = dict(os.environ, LD_LIBRARY_PATH=f"{G4LIB}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    running = []
    print(f'{len(queue)} jobs', flush=True)
    seed = 1000
    while queue or running:
        running = [(p, j) for p, j in running if p.poll() is None]
        load = os.getloadavg()[0]
        mine = int(subprocess.run(['pgrep', '-c', '-f', 'build/hall_g4'], capture_output=True, text=True).stdout or 0)
        # load from other users' jobs: above --busy -> at most --busy-par of ours, else --max-par
        cap = a.busy_par if (load - mine) > a.busy else a.max_par
        cap = max(0, cap - (mine - len(running)))      # jobs left running by an earlier runner count too
        while queue and len(running) < cap:
            j = queue.pop(0)
            seed += 1
            d = WORK / 'runs' / j['tag']
            d.mkdir(parents=True, exist_ok=True)
            pre = d / f"{j['cls']}_{j['first']:07d}"
            if Path(str(pre) + '.json').exists() or Path(str(pre) + '.log').exists():
                continue      # done or started by an earlier runner (check failed jobs by hand)
            cmd = ['nice', '-n', '5', str(EXE), '--source', str(WORK / f"source/src_{j['cls']}.bin"),
                   '--first', str(j['first']), '--n', str(j['n']), '--out', str(pre), '--config', j['config'],
                   '--physics', j['physics'], '--seed', str(zlib.crc32(f"{j['tag']}{j['cls']}{j['first']}".encode()) % 2**30)] + j['extra']
            log = open(str(pre) + '.log', 'w')
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), j))
            print(time.strftime('%H:%M:%S'), 'start', j['tag'], j['cls'], j['first'], j['n'], f'load {load:.1f}',
                  flush=True)
        time.sleep(20)
    print(time.strftime('%H:%M:%S'), 'all done', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
