#!/usr/bin/env python3
"""build_run63_caches.py -- the run63 25.64 deg CF4 rows d575, d625, d675 as pass-builder caches, locally.

Same call as rerun/sps_followup/vbox.py (sps_build_cache.build_cache, 1000 events per plateau), with the builder's RUNS
pointed at a local copy of run_63 (dream_daq.log and the FEU 03 decoded files of operating_00/01, copied from
/eos/experiment/ntof/data/x17/p2_sps_july/runs/run_63 with adler32).  Writes $WORK_DATA/paper2_update/ws3/sps_run63/<key>.pkl,
read by t_estimators.py.
"""
import csv
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path[:0] = [REPO, os.path.join(REPO, 'rerun', 'model_audit'), os.path.join(REPO, 'sps_beam_test_26', 'analysis')]
import sps_build_cache as sbc  # noqa: E402

WD = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws3')
sbc.RUNS = os.path.join(WD, 'runs')
KEYS = ['run63_rot25__d575', 'run63_rot25__d625', 'run63_rot25__d675']


def main():
    reg = {r['key']: r for r in csv.DictReader(open(os.path.join(REPO, 'rerun', 'sps_registry.csv')))}
    out = os.path.join(WD, 'sps_run63'); os.makedirs(out, exist_ok=True)
    for key in KEYS:
        row = reg[key]; evs = {}
        for sub in row['subruns'].split():
            need = 1000 - len(evs)
            if need <= 0:
                break
            got = sbc.build_cache(row['run'], sub, row['dataset'], per_plateau=need, only=[row['plateau']], verbose=False)
            evs.update(got.get(row['plateau'], {}))
        pickle.dump(evs, open(os.path.join(out, f'{key}.pkl'), 'wb'), protocol=4)
        print(key, len(evs), 'events', flush=True)


if __name__ == '__main__':
    main()
