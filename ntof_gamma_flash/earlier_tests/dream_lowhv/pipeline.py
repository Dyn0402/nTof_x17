"""pipeline.py -- fetch, reduce and clean up a list of Feb/May sub-runs (keeps the disk footprint small).

For each (campaign, run, sub-run patterns) entry of PLAN: fetch.py copies decoded_root (FEUs given)
and the small files, reduce.py writes the cache, and the decoded_root files are then deleted (they
can be fetched again). Entries whose caches already exist are skipped by reduce.py.

    ../../../.venv/bin/python pipeline.py [plan_name ...]
"""
import glob
import os
import subprocess
import sys

import lh_io as io

HERE = os.path.dirname(os.path.abspath(__file__))
XRD = os.path.expanduser('~/.venvs/xrd/bin/python')
PY = sys.executable


def sub_globs(lo, hi, step, drift, extra=()):
    return [f'resist_{v}V_drift_{drift}V' for v in range(lo, hi + 1, step)] + list(extra)


PLANS = {
    # He/Eth 96.5/3.5, 6 mm gap, carbon frame: distance (55 vs 20 cm) and target
    'cf6': [
        ('feb', 'run_126', sub_globs(405, 500, 5, 1000)),
        ('feb', 'run_127', ['ALL']),
        ('feb', 'run_128', sub_globs(410, 500, 10, 1000, ['resist_0V_drift_0V'])),
        ('feb', 'run_130', sub_globs(410, 500, 10, 1000)),
        ('feb', 'run_131', sub_globs(410, 500, 10, 1000, ['resist_0V_drift_0V'])),
        ('feb', 'run_136', sub_globs(410, 500, 10, 1000, ['resist_0V_drift_0V'])),
        ('feb', 'run_138', sub_globs(410, 500, 10, 1000, ['resist_0V_drift_0V'])),
    ],
    # 11 mm gap
    'g11': [
        ('feb', 'run_141', sub_globs(410, 500, 10, 800, ['resist_0V_drift_0V', 'resist_495V_drift_800V'])),
    ],
    # He/Eth 30 mm aluminium frame (20 cm): carbon, none, lead, B4C
    'he30': [
        ('feb', 'run_33', sub_globs(300, 440, 20, 600, ['resist_0V_drift_0V', 'resist_0V_drift_600V',
                                                        'resist_310V_drift_600V', 'resist_330V_drift_600V',
                                                        'resist_350V_drift_600V', 'resist_370V_drift_600V',
                                                        'resist_390V_drift_600V', 'resist_410V_drift_600V'])),
        ('feb', 'run_26', sub_globs(300, 440, 20, 600, ['resist_0V_drift_0V', 'resist_0V_drift_600V'])),
        ('feb', 'run_27', sub_globs(300, 440, 20, 600, ['resist_0V_drift_0V', 'resist_0V_drift_600V'])),
        ('feb', 'run_30', sub_globs(300, 440, 20, 600, ['resist_0V_drift_0V', 'resist_0V_drift_600V'])),
    ],
    # He/Eth 6 mm aluminium frame (20 cm): carbon, lead, B4C
    'al6': [
        ('feb', 'run_84', sub_globs(410, 500, 10, 1000, ['resist_0V_drift_0V', 'resist_0V_drift_1000V'])),
        ('feb', 'run_86', sub_globs(410, 500, 10, 1000)),
        ('feb', 'run_88', sub_globs(410, 500, 10, 1000, ['resist_0V_drift_0V', 'resist_0V_drift_1000V'])),
    ],
}


def cached(camp, run, sub):
    return all(os.path.exists(os.path.join(io.cache_dir(), f'{camp}_{run}_{sub}_feu{f}.npz')) for f in (4, 5))


def run_entry(camp, run, subs):
    subs = [s for s in subs if s == 'ALL' or s.startswith('GLOB:') or not cached(camp, run, s)]
    if not subs:
        return
    subprocess.run([XRD, os.path.join(HERE, 'fetch.py'), camp, run] + subs, check=False)
    rdir = os.path.join(io.data_root(), camp, run)
    have = io.list_subruns(camp, run) if os.path.isdir(rdir) else []
    subprocess.run([PY, os.path.join(HERE, 'reduce.py'), camp, run] + have, check=False)
    for sub in have:
        if cached(camp, run, sub):
            for f in glob.glob(os.path.join(rdir, sub, 'decoded_root', '*.root')):
                os.remove(f)


def main():
    names = sys.argv[1:] or list(PLANS)
    only = None
    if names and names[0].startswith('run_'):       # pipeline.py run_128 run_130 : single runs from any plan
        only, names = set(names), list(PLANS)
    for n in names:
        for camp, run, subs in PLANS[n]:
            if only and run not in only:
                continue
            print('==', n, camp, run, len(subs), flush=True)
            run_entry(camp, run, subs)


if __name__ == '__main__':
    main()
