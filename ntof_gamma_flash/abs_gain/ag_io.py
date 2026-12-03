"""ag_io.py -- shared I/O for the absolute-gain study (run_149 beam-off cosmics, full raw readout).

Not run directly; imported by the other scripts in this directory.

- WORK = $WORK_DATA (fallback /media/ucla/work); data copies under WORK/nTof_x17/gamma_flash/abs_gain,
  figures under WORK/nTof_x17/gamma_flash/out/abs_gain, small tables in ./results.
- load_feu(sub, k, feu): decoded_root cube uint16 [event, 20 samples, 512 channels] + eventId.
- strip_positions(): {feu: array(512) strip coordinate (mm) in strip-map frame} from run_config.json.
- Track tables: /media/ucla/work/ntof_pass1/stage3_vt/tracks_run_149_<sub>.parquet.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import uproot

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'common'))
from Mx17StripMap import Mx17StripMap, Detector  # noqa: E402

WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
RUN = 'run_149'
NS, NC = 20, 512
DT_NS = 60.0
FEUS = {'A': (3, 4), 'B': (5, 6), 'C': (7, 8), 'D': (1, 2)}   # (x FEU, y FEU), run_config.json of run_149
STAGE3 = os.path.join(WORK, 'ntof_pass1/stage3_vt')


def data_root():
    return os.path.join(WORK, 'nTof_x17/gamma_flash/abs_gain')


def out_root():
    d = os.path.join(WORK, 'nTof_x17/gamma_flash/out/abs_gain')
    os.makedirs(d, exist_ok=True)
    return d


def results_dir():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(d, exist_ok=True)
    return d


def run_config():
    cfg = json.load(open(os.path.join(data_root(), RUN, 'run_config.json')))
    cfg['detectors'] = [d for d in cfg['detectors']
                        if d['name'] in ('mx17_A', 'mx17_B', 'mx17_C', 'mx17_D') and 'dream_feus' in d]
    return cfg


def strip_positions():
    sm = Mx17StripMap(os.path.join(REPO, 'mx17_m1_map.csv'))
    out = {}
    for d in run_config()['detectors']:
        det = Detector(d['name'], d, sm)
        for feu in det.feu_map:
            pos = np.full(NC, np.nan)
            for ch in range(NC):
                r = det.map_hit(feu, ch)
                if r is None:
                    continue
                x, y = r
                pos[ch] = x if x is not None else y
            out[feu] = pos
    return out


def feu_file(sub, k, feu):
    fs = sorted(glob.glob(os.path.join(data_root(), RUN, sub, 'decoded_root', f'*_{k:03d}_{feu:02d}.root')))
    return fs[0] if fs else None


def load_feu(sub, k, feu):
    """(cube uint16 [ev, NS, NC], eventId int64) -- events with a complete 20x512 record only."""
    t = uproot.open(feu_file(sub, k, feu))['nt']
    a = t.arrays(['eventId', 'sample', 'channel', 'amplitude'], library='np')
    n = len(a['eventId'])
    cube = np.zeros((n, NS, NC), dtype=np.uint16)
    good = np.ones(n, bool)
    for e in range(n):
        s = a['sample'][e]
        if len(s) != NS * NC:
            good[e] = False
            continue
        cube[e, s, a['channel'][e]] = a['amplitude'][e]
    return cube[good], a['eventId'][good].astype(np.int64)


def tracks(sub):
    return pd.read_parquet(os.path.join(STAGE3, f'tracks_{RUN}_{sub}.parquet'))
