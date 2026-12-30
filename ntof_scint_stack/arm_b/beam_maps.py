"""beam_maps.py -- the in-beam wall, plastic and liquid maps of arm B with the unchanged code of ntof_scint_stack (extract, ana).

That code reads tan_raw_x, tan_raw_y (null for B in every table) with k = 1.  Here the r5 rows of B are copied into a private track
directory with the per-pulse velocity tangents in those columns (tan_raw_x = b_tanx, tan_raw_y = -b_tany, because stage 3 stores the y
tangent with the opposite sign).  `gated` of B in r5 = velocity classes I-III and clean.  A, C, D were done by the same code on
2026-12-27 (ntof_pass2/ana_r5/scint_stack).

    python -m ntof_scint_stack.arm_b.beam_maps [--jobs 3]     # writes $WORK_DATA/ntof_arm_b/{view_b,scint}
"""
import argparse
import os
import shutil
import subprocess
import sys

import pandas as pd

from ntof_scint_stack.arm_b.common import OUT, R5, SLIM
from ntof_scint_stack.extract import TRACK_COLS

VIEW = OUT / 'view_b'
NO_B = ('run_126', 'run_128', 'run_135', 'run_141')     # no pulse with a usable cathode voltage: not one gated B track, and extract stops on an empty run


def view():
    VIEW.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(R5.glob('tracks_run_*_stat*.parquet')):
        t = pd.read_parquet(f, columns=TRACK_COLS + ['b_tanx', 'b_tany'], filters=[('arm', '==', 'B')])
        t['tan_raw_x'], t['tan_raw_y'], t['k_arm'] = t.b_tanx.astype(float), -t.b_tany.astype(float), 1.0
        t['x_slope_reliable'] = t['y_slope_reliable'] = True
        if f.name.rsplit('_stat')[0].replace('tracks_', '') in NO_B:
            continue
        n += int(t.gated.astype('boolean').fillna(False).sum())
        t[TRACK_COLS].to_parquet(VIEW / f.name, index=False)
        shutil.copy2(f.with_suffix('.meta.json'), VIEW)
    print('gated B tracks', n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', default='3')
    a = ap.parse_args()
    view()
    env = dict(os.environ, X17_SCINT_OUT=str(OUT / 'scint'), X17_PASS='ntof_pass2')
    for c in (['extract', '--src', str(VIEW), '--slim', str(SLIM), '--jobs', a.jobs], ['ana', '--arms', 'B', '--jobs', '1']):
        subprocess.run([sys.executable, '-m', f'ntof_scint_stack.{c[0]}', *c[1:]], env=env, check=True)


if __name__ == '__main__':
    main()
