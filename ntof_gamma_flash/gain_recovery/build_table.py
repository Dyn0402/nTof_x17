"""build_table.py -- one compact table of every pass-1 track with the pulse intensity attached.

Reads the stage3_vt track tables (stat090 production sub-runs, run_79 onward, arms A-D) and the per-trigger
intensities fetched by fetch_intensity.py, and writes <out>/tracks_sag.parquet with the columns the sag analysis
needs plus `e10` (pulse intensity, 1e10 protons), `dedicated` (e10 > 600), `ntof_run`.

    ../../.venv/bin/python build_table.py [--tracks DIR] [--inten DIR] [--out DIR]
"""
import argparse, glob, os, re
from pathlib import Path
import numpy as np
import pandas as pd

WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
COLS = ['run', 'subrun', 'event_id', 'arm', 'track_id', 'event_class', 'bunch', 'x_local', 'y_local', 'tanx', 'tany',
        'gated', 'x_quality_ok', 'y_quality_ok', 'q_total', 'q_per_len', 'x_q_sum', 'y_q_sum', 'x_n_strips',
        'y_n_strips', 'path_len_mm', 't_since_flash_ns', 'is_flash', 'n_coinc_arms', 'coinc_A', 'coinc_B', 'coinc_C',
        'coinc_D', 'wall_A', 'wall_B', 'wall_C', 'wall_D', 'plastic_A', 'plastic_B', 'plastic_C', 'plastic_D',
        'x_cens_frac', 'y_cens_frac', 'censored_window', 'x_t0', 'y_t0', 'x_ftst', 'y_ftst']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tracks', default=f'{WORK}/ntof_pass1/stage3_vt')
    ap.add_argument('--inten', default=f'{WORK}/nTof_x17/gamma_flash/sag/intensity')
    ap.add_argument('--out', default=f'{WORK}/nTof_x17/gamma_flash/sag')
    a = ap.parse_args()
    parts = []
    for p in sorted(glob.glob(a.tracks + '/tracks_run_*_stat090_*.parquet')):
        run, sub = re.search(r'tracks_(run_\d+)_(stat090_\d+)', p).groups()
        if int(run[4:]) < 79:
            continue
        d = pd.read_parquet(p, columns=COLS)
        i = pd.read_parquet(f'{a.inten}/intensity_{run}_{sub}.parquet')[['eventId', 'ntof_run', 'intensity_e10', 'has_beam']]
        i = i.drop_duplicates('eventId').rename(columns={'eventId': 'event_id', 'intensity_e10': 'e10'})
        d = d.merge(i, on='event_id', how='left')
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d['dedicated'] = d['e10'] > 600
    d.to_parquet(Path(a.out) / 'tracks_sag.parquet')
    print(len(d), 'tracks;', d['e10'].notna().mean(), 'with e10')
    print(d.groupby('arm').size())
    print(pd.cut(d['e10'], [0, 10, 50, 200, 300, 500, 600, 700, 1000, 3000]).value_counts().sort_index())


main()
