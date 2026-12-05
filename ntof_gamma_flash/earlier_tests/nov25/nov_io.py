"""nov_io.py -- shared I/O for the Nov-Dec 2025 n_TOF DREAM test (two RD5 Micromegas on FEU 5).

Not run directly; imported by the other scripts of this directory.

- raw_dir(run), dec_dir(run): $WORK_DATA/nTof_x17/gamma_flash/earlier/nov25/{raw,dec}/run_N
- fdf_files(run, feu): local .fdf files of a run (fetched by fetch.py)
- decode(fdf): runs the mm_strip_reconstruction DREAM decoder (build-r6404-g4114) -> .root in dec_dir
- load(run, idx, feu): cube uint16 [event, channel, sample], eventId, timestamp (10 ns ticks)
- prg_pedestal(run, feu): per-channel pedestal from the most recent pedestal run before the run
- CONNECTORS: DREAM connector (1..7, 64 channels each, FEU 5) -> (board, view). From Dylan's
  plot_waveforms_array.py (11 Dec 2025): strip board x = connectors 1, 2 and y = 3, 4; plein board x = 5,
  y = 6, 7. Connector 8 is masked in every config. The view letters are Dylan's; which physical direction
  each view measures on the hall floor / vertical mounting is not recorded.
"""
import glob
import os
import re
import subprocess

import numpy as np
import pandas as pd
import uproot

WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
BASE = os.path.join(WORK, 'nTof_x17/gamma_flash/earlier/nov25')
HERE = os.path.dirname(os.path.abspath(__file__))
DECODER = os.path.expanduser('~/CLionProjects/mm_strip_reconstruction/build-r6404-g4114/decoder/decode')
NCH = 448
RAIL_HI = 4090
CONNECTORS = {1: ('strip', 'x'), 2: ('strip', 'x'), 3: ('strip', 'y'), 4: ('strip', 'y'),
              5: ('plein', 'x'), 6: ('plein', 'y'), 7: ('plein', 'y')}
GROUPS = {'strip_x': [1, 2], 'strip_y': [3, 4], 'plein_x': [5], 'plein_y': [6, 7]}

PED_DIRS = ['pedestal_old', 'pedestal_28_11_25', 'pedestal_30_11_25_11_14', 'ped_thresh_30_11_25_11_35',
            'ped_thresh_30_11_25_14_40', 'ped_thresh_1_12_25_18_30']


def raw_dir(run):
    return os.path.join(BASE, 'raw', f'run_{run}')


def dec_dir(run):
    d = os.path.join(BASE, 'dec', f'run_{run}')
    os.makedirs(d, exist_ok=True)
    return d


def out_dir(sub=''):
    d = os.path.join(BASE, 'out', sub)
    os.makedirs(d, exist_ok=True)
    return d


def cache_dir():
    d = os.path.join(BASE, 'cache')
    os.makedirs(d, exist_ok=True)
    return d


def results_dir():
    d = os.path.join(HERE, 'results')
    os.makedirs(d, exist_ok=True)
    return d


def runtable():
    return pd.read_csv(os.path.join(HERE, 'results', 'runtable.csv')).set_index('run')


def fdf_files(run, feu=5):
    fs = glob.glob(os.path.join(raw_dir(run), f'*_{feu:02d}.fdf'))
    return sorted(fs, key=lambda p: int(re.search(r'_(\d{3})_\d\d\.fdf$', p).group(1)))


def file_index(path):
    return int(re.search(r'_(\d{3})_\d\d\.(fdf|root)$', path).group(1))


def decode(fdf, keep_fdf=True):
    run = int(re.search(r'run_(\d+)', fdf).group(1))
    out = os.path.join(dec_dir(run), os.path.basename(fdf).replace('.fdf', '.root'))
    if not os.path.exists(out):
        r = subprocess.run([DECODER, fdf, out], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        with open(out + '.log', 'w') as f:
            f.write(r.stdout[-4000:])
    return out


def load_root(path, nch=NCH):
    t = uproot.open(path)['nt']
    a = t.arrays(['eventId', 'timestamp', 'sample', 'channel', 'amplitude'], library='np')
    nev = len(a['eventId'])
    if nev == 0:
        return None
    ns = int(max(s.max() for s in a['sample'] if len(s))) + 1
    cube = np.zeros((nev, nch, ns), dtype=np.uint16)
    good = np.ones(nev, bool)
    for i in range(nev):
        s, c, v = a['sample'][i], a['channel'][i], a['amplitude'][i]
        if len(s) != nch * ns:
            good[i] = False
            m = c < nch
            cube[i, c[m], s[m]] = v[m]
            continue
        cube[i, c, s] = v
    return cube, a['eventId'], a['timestamp'], good


def load(run, idx=0, feu=5):
    fs = [f for f in fdf_files(run, feu) if file_index(f) == idx]
    if not fs:
        raise FileNotFoundError(f'run {run} file {idx} feu {feu}')
    return load_root(decode(fs[0]))


def ped_dir_for(run):
    rt = runtable()
    start = pd.Timestamp(rt.loc[run, 'start'])
    best = None
    for d in PED_DIRS:
        cf = glob.glob(os.path.join(BASE, 'raw', d, 'Mx17_init_*.cfg_cpy'))
        m = re.search(r'(\d{6})_(\d\d)H(\d\d)', cf[0])
        t = pd.Timestamp(f'20{m.group(1)[:2]}-{m.group(1)[2:4]}-{m.group(1)[4:]} {m.group(2)}:{m.group(3)}')
        if t <= start:
            best = d
    return best


def prg_pedestal(run, feu=5, which=None):
    d = which or ped_dir_for(run)
    fs = glob.glob(os.path.join(BASE, 'raw', d, f'*_{feu:02d}_ped.prg'))
    if not fs:
        return None
    ped = np.full(512, np.nan)
    for line in open(fs[0]):
        if not line.startswith('0x'):
            continue
        body = line.split('--')[1]
        c = int(body.split(' C')[1].split('D')[0])
        for part in body.split(' D')[1:]:
            dd, v = part.strip().split('-')
            v = int(v, 16)
            if v >= 0x2000:
                v -= 0x4000
            ped[int(dd) * 64 + c] = 256 - v
    return ped[:NCH]


def conn_of(ch):
    return ch // 64 + 1


def group_channels(name):
    return np.concatenate([np.arange((k - 1) * 64, k * 64) for k in GROUPS[name]])
