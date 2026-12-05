"""lh_io.py -- shared I/O for the Feb/May 2026 flash-in-window DREAM study (dream_lowhv).

Not run directly; imported by the other scripts in this directory.

- data_root(): $WORK_DATA/nTof_x17/gamma_flash/earlier/dream_lowhv  (fetch.py puts <camp>/<run>/<sub>/ here)
- out_root():  $WORK_DATA/nTof_x17/gamma_flash/earlier/dream_lowhv/out (figures)
- load_feu(camp, run, sub, feu): decoded_root cube uint16 [event, sample(510), channel(512)] + eventId, timestamp
- prg_pedestal(): the per-channel pedestal of the pedestal run loaded by the DAQ (*_ped.prg)
- strip_positions(): FEU channel -> strip coordinate (mm) through the repo's mx17_m1_map.csv and
  common/Mx17StripMap.Detector with the run's own run_config.json. For each FEU the coordinate is
  the one its strips measure: s = 0.78 mm x (strip index on the detector), 0 .. 398.6 mm.
- hv_summary(): median resist/drift vmon and imon of a sub-run (first 15 s skipped).
- beam_e10(): PS intensity per DREAM event, matched to the FTN.BCT.477 log by time (see match()).
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'common'))
from Mx17StripMap import Mx17StripMap, Detector  # noqa: E402

WORK = os.environ.get('WORK_DATA', '/media/ucla/work')
NC = 512
DT_NS = 20.0
INTENSITY_DIRS = {'feb': os.path.expanduser('~/x17/feb_beam/ntof_bunch_intensities'),
                  'may': os.path.expanduser('~/x17/may_beam/ntof_bunch_intensities')}


def data_root():
    return os.path.join(WORK, 'nTof_x17/gamma_flash/earlier/dream_lowhv')


def out_root():
    d = os.path.join(data_root(), 'out')
    os.makedirs(d, exist_ok=True)
    return d


def cache_dir():
    d = os.path.join(data_root(), 'cache')
    os.makedirs(d, exist_ok=True)
    return d


def results_dir():
    d = os.path.join(HERE, 'results')
    os.makedirs(d, exist_ok=True)
    return d


def subrun_dir(camp, run, sub):
    return os.path.join(data_root(), camp, run, sub)


def run_config(camp, run):
    return json.load(open(os.path.join(data_root(), camp, run, 'run_config.json')))


def list_subruns(camp, run):
    d = os.path.join(data_root(), camp, run)
    return sorted(s for s in os.listdir(d) if glob.glob(os.path.join(d, s, 'decoded_root', '*.root')))


def feu_file(camp, run, sub, feu):
    fs = sorted(glob.glob(os.path.join(subrun_dir(camp, run, sub), 'decoded_root', f'*_{feu:02d}.root')))
    return fs


def load_feu(camp, run, sub, feu, entry_stop=None):
    """Return (cube uint16 [ev, NS, NC], eventId, timestamp, NS) or None. Concatenates files."""
    fs = feu_file(camp, run, sub, feu)
    if not fs:
        return None
    cubes, eids, tss = [], [], []
    ns = None
    for f in fs:
        t = uproot.open(f)['nt']
        a = t.arrays(['eventId', 'timestamp', 'sample', 'channel', 'amplitude'], entry_stop=entry_stop,
                     library='np')
        n = len(a['eventId'])
        if n == 0:
            continue
        if ns is None:
            ns = int(max(int(a['sample'][i].max()) for i in range(min(n, 5))) + 1)
        cube = np.zeros((n, ns, NC), dtype=np.uint16)
        good = np.ones(n, bool)
        for e in range(n):
            s = a['sample'][e]
            if len(s) != ns * NC:
                good[e] = False
                continue
            cube[e, s, a['channel'][e]] = a['amplitude'][e]
        cubes.append(cube[good])
        eids.append(a['eventId'][good].astype(np.int64))
        tss.append(a['timestamp'][good].astype(np.int64))
    if not cubes:
        return None
    return np.concatenate(cubes), np.concatenate(eids), np.concatenate(tss), ns


def prg_pedestal(camp, run, sub, feu):
    fs = glob.glob(os.path.join(subrun_dir(camp, run, sub), 'raw_daq_data', f'*_{feu:02d}_ped.prg'))
    if not fs:
        return None
    ped = np.full(NC, np.nan)
    for line in open(fs[0]):
        if not line.startswith('0x'):
            continue
        body = line.split('--')[1]
        c = int(body.split(' C')[1].split('D')[0])
        for part in body.split(' D')[1:]:
            d, v = part.strip().split('-')[:2]
            v = int(v.split()[0], 16)
            if v >= 0x2000:
                v -= 0x4000
            ped[int(d) * 64 + c] = 256 - v      # memory holds (256 - pedestal), 14-bit signed
    return ped


def prg_sigma(camp, run, sub, feu):
    """Pedestal-run noise per channel (ADC) from *_thr.prg: thr = 256 + 5 sigma."""
    fs = glob.glob(os.path.join(subrun_dir(camp, run, sub), 'raw_daq_data', f'*_{feu:02d}_thr.prg'))
    if not fs:
        return None
    vals = np.full(NC, np.nan)
    for line in open(fs[0]):
        if not line.startswith('0x'):
            continue
        body = line.split('--')[1]
        c = int(body.split(' C')[1].split('D')[0])
        for part in body.split(' D')[1:]:
            d, v = part.strip().split('-')[:2]
            vals[int(d) * 64 + c] = int(v.split()[0], 16)
    return (vals - 256.0) / 5.0


def detectors(camp, run):
    cfg = run_config(camp, run)
    sm = Mx17StripMap(os.path.join(REPO, 'mx17_m1_map.csv'))
    inc = cfg.get('included_detectors')
    out = {}
    for d in cfg['detectors']:
        if inc and d['name'] not in inc:
            continue
        if 'dream_feus' not in d:
            continue
        out[d['name']] = (Detector(d['name'], d, sm), d)
    return out


def strip_positions(camp, run):
    """{feu: (det_name, axis_label, array(512) of strip coordinate mm)}; axis_label is the run_config key
    letter of the connectors on that FEU (Feb: 'x' = FEU 4, 'y' = FEU 5)."""
    out = {}
    for name, (det, d) in detectors(camp, run).items():
        for feu, lst in det.feu_map.items():
            pos = np.full(NC, np.nan)
            for ch in range(NC):
                r = det.map_hit(feu, ch)
                if r is None:
                    continue
                x, y = r
                pos[ch] = x if x is not None else y
            out[feu] = (name, lst[0][0], pos)
    return out


def read_hv(camp, run, sub):
    f = os.path.join(subrun_dir(camp, run, sub), 'hv_monitor.csv')
    if not os.path.exists(f):
        return None
    df = pd.read_csv(f)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    return df


def hv_summary(camp, run, sub, skip_s=15):
    """{det_name: {resist_vmon, resist_v0, resist_imon, drift_vmon, ...}} median over the sub-run."""
    df = read_hv(camp, run, sub)
    if df is None:
        return None
    df = df[df['timestamp'] >= df['timestamp'].iloc[0] + pd.Timedelta(seconds=skip_s)]
    out = {}
    for name, (det, d) in detectors(camp, run).items():
        r = {}
        for role, (card, ch) in d['hv_channels'].items():
            for q in ('v0', 'vmon', 'imon'):
                col = f'{card}:{ch} {q}'
                r[f'{role}_{q}'] = float(df[col].median()) if col in df and len(df) else np.nan
        out[name] = r
    return out


def run_start(camp, run, sub):
    f = os.path.join(subrun_dir(camp, run, sub), 'raw_daq_data', 'run_time.txt')
    txt = open(f).read()
    m = re.search(r'Run Start Time:\s*([0-9.]+)', txt)
    return float(m.group(1))


_LOG = {}


def load_intensity(camp):
    if camp in _LOG:
        return _LOG[camp]
    dfs = []
    for f in sorted(glob.glob(os.path.join(INTENSITY_DIRS[camp], '*.csv'))):
        df = pd.read_csv(f, skiprows=3, names=['t_us', 'e10'])
        dfs.append(df)
    df = pd.concat(dfs).drop_duplicates('t_us').sort_values('t_us')
    _LOG[camp] = (df['t_us'].to_numpy(float) * 1e-6, df['e10'].to_numpy(float))
    return _LOG[camp]


def beam_e10(camp, run, sub, ts, proxy=None, tol_s=0.3, search_s=60.0, step_s=0.02):
    """Match DREAM events to the PS intensity log. Event time = run start + (ts - ts0) x 10 ns + offset;
    the offset with the most matches (|dt| < tol_s) is kept, ties broken by the correlation of the
    matched intensity with a DREAM-side proxy. Returns dict(e10, offset_s, n_match, corr)."""
    t0 = run_start(camp, run, sub)
    tl, il = load_intensity(camp)
    sel = (tl > t0 - 2 * search_s) & (tl < t0 + 2 * search_s + 4000)
    tl, il = tl[sel], il[sel]
    if len(tl) < 3:
        return dict(e10=np.full(len(ts), np.nan), offset_s=np.nan, n_match=0, corr=np.nan)
    rel = (ts - ts[0]) * 1e-8
    res = []
    for off in np.arange(-search_s, search_s, step_s):
        te = t0 + rel + off
        j = np.clip(np.searchsorted(tl, te), 1, len(tl) - 1)
        jj = np.where(np.abs(tl[j - 1] - te) < np.abs(tl[j] - te), j - 1, j)
        dt = np.abs(tl[jj] - te)
        ok = dt < tol_s
        res.append((int(ok.sum()), off, jj, ok))
    nmax = max(r[0] for r in res)
    cands = [r for r in res if r[0] == nmax]
    best, bc = None, -9
    for r in cands:
        e = np.where(r[3], il[r[2]], np.nan)
        c = -9
        if proxy is not None:
            m = np.isfinite(e) & np.isfinite(proxy) & (e > 50)
            if m.sum() > 5 and np.std(e[m]) > 0:
                c = np.corrcoef(e[m], proxy[m])[0, 1]
        if best is None or c > bc + 1e-6:
            best, bc = r, c
    e10 = np.where(best[3], il[best[2]], np.nan)
    return dict(e10=e10, offset_s=float(best[1]), n_match=int(best[0]), corr=float(bc), n_cands=len(cands))
