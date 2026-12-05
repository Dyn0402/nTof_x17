"""earlier_lib.py -- shared helpers for the Feb/May 2026 HV-current flash-charge reduction.

Paths, bunch-intensity loader (n_TOF FTN.BCT.477 TOTAL_INTENSITY, unix microseconds UTC, value in 1e10 protons),
hv_monitor reader (timestamps are local wall-clock strings written by the DAQ PC; parsed in Europe/Paris, which is
what the DAQ PC used -- verified by the pulse/imon cross-correlation in check_timesync.py), and the per-run
detector -> HV channel map read from run_config.json."""
import csv, glob, json, os, re, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np

WD = os.environ.get('WORK_DATA', '/media/ucla/work')
HVROOT = f'{WD}/nTof_x17/gamma_flash/earlier/hv_current/hvmon'
OUTFIG = f'{WD}/nTof_x17/gamma_flash/earlier/hv_current/figures'
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
INTDIR = {'feb_beam': os.path.expanduser('~/x17/feb_beam/ntof_bunch_intensities'),
          'may_beam': os.path.expanduser('~/x17/may_beam/ntof_bunch_intensities')}
PULSE_E10_MIN = 100.0
TZ = ZoneInfo('Europe/Paris')


def load_pulses(camp, tshift=0.0):
    ts, val = [], []
    for p in sorted(glob.glob(os.path.join(INTDIR[camp], 'ntof_bunch_intensities_*.csv'))):
        a = np.genfromtxt(p, delimiter=',', skip_header=3)
        if a.ndim != 2: continue
        ts.append(a[:, 0] / 1e6); val.append(a[:, 1])
    t = np.concatenate(ts); v = np.concatenate(val)
    o = np.argsort(t); t, v = t[o], v[o]
    u = np.r_[True, np.diff(t) > 0.01]; t, v = t[u], v[u]
    cover = (t.min(), t.max())
    m = v > PULSE_E10_MIN
    return t[m] + tshift, v[m], cover


def parse_local(s):
    return dt.datetime.strptime(s.strip()[:19], '%Y-%m-%d %H:%M:%S').replace(tzinfo=TZ).timestamp()


def read_hv(path):
    cols, times = {}, []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            try: times.append(parse_local(row['timestamp']))
            except (KeyError, ValueError, TypeError): continue
            for k, v in row.items():
                if k == 'timestamp' or k is None: continue
                try: cols.setdefault(k, []).append(float(v))
                except (ValueError, TypeError): cols.setdefault(k, []).append(np.nan)
    out = {k: np.asarray(v, float) for k, v in cols.items() if len(v) == len(times)}
    out['t'] = np.asarray(times, float)
    return out


def run_num(r):
    return int(re.match(r'run_(\d+)', r).group(1))


def run_config(camp, run):
    p = f'{HVROOT}/{camp}/{run}/run_config.json'
    try: return json.load(open(p))
    except Exception: return {}


# Feb runs 14-17 ran before the HV was moved to the CEA crate channels in run_config.json (which still say 3:0/0:7):
# the hv_monitor.csv columns and setpoints show resist = 5:0, drift = 1:1 (runs 14-16, n_TOF crate) and
# resist = 1:1, drift = 5:0 (run_17).  Runs 1-13 have no HV columns.
FEB_OVERRIDE = {14: ('5:0', '1:1'), 15: ('5:0', '1:1'), 16: ('5:0', '1:1'), 17: ('1:1', '5:0')}


def det_channels(cfg):
    """{det name: (resist 'c:ch', drift 'c:ch')} for the included Micromegas."""
    out = {}
    rn = cfg.get('run_name', '')
    if 'beam_feb' in cfg.get('base_out_dir', '') and re.match(r'run_\d+$', rn) and run_num(rn) in FEB_OVERRIDE:
        return {'mx17_1': FEB_OVERRIDE[run_num(rn)]}
    inc = cfg.get('included_detectors', [])
    for d in cfg.get('detectors', []):
        if d.get('name') not in inc or d.get('det_type') != 'mx17': continue
        hv = d.get('hv_channels', {})
        if 'resist' in hv:
            r = '%d:%d' % tuple(hv['resist']); dr = '%d:%d' % tuple(hv['drift']) if 'drift' in hv else None
            out[d['name']] = (r, dr)
    return out


def subruns(camp, run):
    d = f'{HVROOT}/{camp}/{run}'
    return sorted(s for s in os.listdir(d) if os.path.exists(f'{d}/{s}/hv_monitor.csv'))


def all_runs(camp):
    return sorted((r for r in os.listdir(f'{HVROOT}/{camp}') if re.match(r'run_\d+$', r)), key=run_num)
