"""dl_io.py -- shared I/O and geometry for the DREAM low-gain (run_6 resist-drop) flash study.

Not run directly; imported by the other scripts in this directory.

- data_root(): $WORK_DATA/nTof_x17/gamma_flash/dream_lowgain (fallback /media/ucla/work/...)
- out_root():  $WORK_DATA/nTof_x17/gamma_flash/out/dream_lowgain
- load_feu(run, sub, feu): decoded_root cube uint16 [event, sample(400), channel(512)] + eventId, timestamp
- read_hv(run, sub): hv_monitor.csv as a DataFrame
- chamber map from run_config.json (FEU -> chamber, view), strip positions from the repo's
  mx17_m1_map.csv through common/Mx17StripMap.Detector (the reconstruction's own convention):
  x_map, y_map in mm, 0..398.58, plane centre 199.29.
  Orientation (COORDINATES.md): y_map increases upward (+y global, beam direction, downstream);
  x_map runs along -u (u = local x; U_HAT per arm in ntof_tracking/reco/geometry.py).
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
NS, NC = 400, 512
DT_NS = 20.0
STRIP_HALF = 199.29
ARM_U_HAT = {'A': (1, 0, 0), 'B': (0, 0, 1), 'C': (-1, 0, 0), 'D': (0, 0, -1)}


def data_root():
    return os.path.join(WORK, 'nTof_x17/gamma_flash/dream_lowgain')


def out_root():
    d = os.path.join(WORK, 'nTof_x17/gamma_flash/out/dream_lowgain')
    os.makedirs(d, exist_ok=True)
    return d


def results_dir():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(d, exist_ok=True)
    return d


def run_config(run='run_6'):
    """run_config.json with only the four MX17 chambers (A-D) kept in 'detectors'."""
    cfg = json.load(open(os.path.join(data_root(), run, 'run_config.json')))
    cfg['detectors'] = [d for d in cfg['detectors']
                        if d['name'] in ('mx17_A', 'mx17_B', 'mx17_C', 'mx17_D') and 'dream_feus' in d]
    return cfg


def feu_table(run='run_6'):
    """{feu: (chamber_letter, view)} from run_config.json."""
    out = {}
    for d in run_config(run)['detectors']:
        arm = d['name'].split('_')[1]
        for key, (feu, con) in d['dream_feus'].items():
            out[feu] = (arm, key[0])
    return out


def hv_channels(run='run_6'):
    """{arm: {'resist': '5:1', 'drift': '9:0'}}"""
    out = {}
    for d in run_config(run)['detectors']:
        arm = d['name'].split('_')[1]
        out[arm] = {k: f'{v[0]}:{v[1]}' for k, v in d['hv_channels'].items()}
    return out


def strip_positions(run='run_6'):
    """{feu: array(512) of strip coordinate in mm (x_map for x FEUs, y_map for y FEUs)}"""
    sm = Mx17StripMap(os.path.join(REPO, 'mx17_m1_map.csv'))
    cfg = run_config(run)
    out = {}
    for d in cfg['detectors']:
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


def det_centres(run='run_6'):
    return {d['name'].split('_')[1]: d['det_center_coords'] for d in run_config(run)['detectors']}


def beam_axis_xmap(run='run_6'):
    """x_map (mm) of the projection of the beam axis (global x=z=0) on each arm's x view.
    u_local = -(x_map - 199.29); global = centre + u * U_HAT  =>  u_beam = -centre.U_HAT."""
    out = {}
    for arm, c in det_centres(run).items():
        uh = ARM_U_HAT[arm]
        cu = c['x'] * uh[0] + c['z'] * uh[2]
        u_beam = -cu
        out[arm] = STRIP_HALF - u_beam
    return out


def subrun_dir(run, sub):
    return os.path.join(data_root(), run, sub)


def feu_file(run, sub, feu):
    fs = sorted(glob.glob(os.path.join(subrun_dir(run, sub), 'decoded_root', f'*_{feu:02d}.root')))
    return fs[0] if fs else None


def load_feu(run, sub, feu, entry_stop=None):
    """Return (cube uint16 [ev, NS, NC], eventId, timestamp) or None."""
    f = feu_file(run, sub, feu)
    if f is None:
        return None
    t = uproot.open(f)['nt']
    a = t.arrays(['eventId', 'timestamp', 'sample', 'channel', 'amplitude'],
                 entry_stop=entry_stop, library='np')
    n = len(a['eventId'])
    cube = np.zeros((n, NS, NC), dtype=np.uint16)
    good = np.ones(n, bool)
    for e in range(n):
        s = a['sample'][e]
        c = a['channel'][e]
        if len(s) != NS * NC:
            good[e] = False
        cube[e, s, c] = a['amplitude'][e]
    return cube[good], a['eventId'][good].astype(np.int64), a['timestamp'][good].astype(np.int64)


def read_hv(run, sub):
    f = os.path.join(subrun_dir(run, sub), 'hv_monitor.csv')
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


def list_subruns(run, prefix=''):
    d = os.path.join(data_root(), run)
    return sorted([s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s)) and s.startswith(prefix)
                   and glob.glob(os.path.join(d, s, 'decoded_root', '*.root'))])


def hv_summary(run, sub, skip_s=15):
    """Per arm: median set (v0) and monitored (vmon) voltage and current (imon, uA) of the resist
    and drift channels over the sub-run, skipping the first skip_s seconds (ramp)."""
    df = read_hv(run, sub)
    if df is None:
        return None
    df = df[df['timestamp'] >= df['timestamp'].iloc[0] + pd.Timedelta(seconds=skip_s)]
    out = {}
    for arm, ch in hv_channels(run).items():
        r = {}
        for role, c in ch.items():
            for q in ('v0', 'vmon', 'imon'):
                col = f'{c} {q}'
                r[f'{role}_{q}'] = float(df[col].median()) if col in df else np.nan
            col = f'{c} vmon'
            r[f'{role}_vmon_min'] = float(df[col].min()) if col in df else np.nan
            r[f'{role}_vmon_max'] = float(df[col].max()) if col in df else np.nan
        out[arm] = r
    return out


def _read_prg(path):
    vals = np.full(NC, np.nan)
    for line in open(path):
        if not line.startswith('0x'):
            continue
        body = line.split('--')[1]
        c = int(body.split(' C')[1].split('D')[0])
        for part in body.split(' D')[1:]:
            d, v = part.strip().split('-')[:2]
            vals[int(d) * 64 + c] = int(v.split()[0], 16)
    return vals


def prg_sigma(run, sub, feu):
    """Pedestal-run noise per channel (ADC) from the *_thr.prg file: thr = 256 + 5 sigma."""
    fs = glob.glob(os.path.join(subrun_dir(run, sub), 'raw_daq_data', f'*_{feu:02d}_thr.prg'))
    if not fs:
        return None
    return (_read_prg(fs[0]) - 256.0) / 5.0
