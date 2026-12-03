"""beam_match.py -- give every DREAM event of a sub-run its PS proton-pulse intensity.

The beam_watcher log (slow_control/beam_intensity/beam_intensity_<date>.csv, one row per PS
basic period with NXCALS time and intensity in 1e10 protons; non-n_TOF cycles read ~0) is
matched to the DREAM event times. DREAM event time = run start (raw_daq_data/run_time.txt,
unix) + (timestamp - timestamp[0]) x 10 ns + offset. The offset is scanned over +-SEARCH_S
and the lock with the most events within TOL_S of a logged pulse is kept. Because the PS
supercycle repeats, several offsets can tie on the count; ties are broken by the correlation
between the matched intensity and a DREAM-side intensity proxy (passed in), and any
remaining tie is reported (lock_ambiguous=True), not silently resolved.

Also returns, for every event, whether a non-n_TOF cycle (intensity < 50e10) or nothing was
matched.

    ../../.venv/bin/python beam_match.py --run run_6 --sub scan_drift800_resistdrop310
Library use: match(run, sub, proxy=None) -> dict(offset_s, n_match, e10[array], ...)
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

import dl_io as io

BEAM_LOG = os.environ.get('X17_BEAM_LOG', '/media/dylan/data/x17/beam_july/slow_control/beam_intensity')
TOL_S = 0.3
SEARCH_S = 60.0
STEP_S = 0.02


def run_start(run, sub):
    f = os.path.join(io.subrun_dir(run, sub), 'raw_daq_data', 'run_time.txt')
    txt = open(f).read()
    m = re.search(r'Run Start Time:\s*([0-9.]+)', txt)
    return float(m.group(1))


def load_log(t0):
    day = pd.Timestamp(t0, unit='s').strftime('%Y-%m-%d')
    days = {day, pd.Timestamp(t0 - 3600, unit='s').strftime('%Y-%m-%d'),
            pd.Timestamp(t0 + 3600, unit='s').strftime('%Y-%m-%d')}
    dfs = []
    for d in sorted(days):
        f = os.path.join(BEAM_LOG, f'beam_intensity_{d}.csv')
        if os.path.exists(f):
            dfs.append(pd.read_csv(f))
    df = pd.concat(dfs).drop_duplicates('unix_ts').sort_values('unix_ts')
    return df['unix_ts'].to_numpy(float), df['intensity_e10'].to_numpy(float)


def match(run, sub, ts, proxy=None):
    t0 = run_start(run, sub)
    tl, il = load_log(t0)
    sel = (tl > t0 - 2 * SEARCH_S) & (tl < t0 + 2 * SEARCH_S + 1000)
    tl, il = tl[sel], il[sel]
    rel = (ts - ts[0]) * 1e-8
    best = []
    for off in np.arange(-SEARCH_S, SEARCH_S, STEP_S):
        te = t0 + rel + off
        j = np.clip(np.searchsorted(tl, te), 1, len(tl) - 1)
        jj = np.where(np.abs(tl[j - 1] - te) < np.abs(tl[j] - te), j - 1, j)
        dt = np.abs(tl[jj] - te)
        ok = dt < TOL_S
        best.append((ok.sum(), off, jj, ok, dt))
    nmax = max(b[0] for b in best)
    cands = [b for b in best if b[0] >= nmax - 1]
    # group candidates into distinct locks (> 1 s apart)
    locks = []
    for b in sorted(cands, key=lambda b: b[1]):
        if not locks or b[1] - locks[-1][-1][1] > 1.0:
            locks.append([b])
        else:
            locks[-1].append(b)
    lock_best = []
    for g in locks:
        b = min(g, key=lambda b: (-b[0], np.median(b[4][b[3]]) if b[3].any() else 9))
        e10 = np.where(b[3], il[b[2]], np.nan)
        r = np.nan
        if proxy is not None:
            m = np.isfinite(e10) & np.isfinite(proxy) & (e10 > 50)
            if m.sum() > 5:
                r = np.corrcoef(e10[m], proxy[m])[0, 1]
        lock_best.append((b, e10, r))
    if proxy is not None:
        lock_best.sort(key=lambda x: (-(x[0][0]), -np.nan_to_num(x[2], nan=-9)))
    else:
        lock_best.sort(key=lambda x: -x[0][0])
    b, e10, r = lock_best[0]
    tied = [x for x in lock_best if x[0][0] == b[0]
            and (proxy is None or abs(np.nan_to_num(x[2], nan=-9) - np.nan_to_num(r, nan=-9)) < 0.05)]
    ambiguous = len(tied) > 1
    if ambiguous:
        # supercycle images: identical counts and correlations; keep the one closest to the
        # run-start anchor. The dedicated/parasitic labels agree between images (checked).
        b, e10, r = min(tied, key=lambda x: abs(x[0][1]))
    return dict(offset_s=b[1], n_match=int(b[0]), n_ev=len(ts), e10=e10, corr=r,
                n_locks=len(lock_best), lock_ambiguous=bool(ambiguous),
                other_locks=[(x[0][1], int(x[0][0]), x[2]) for x in lock_best[1:4]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='run_6')
    ap.add_argument('--sub', required=True)
    a = ap.parse_args()
    d = np.load(os.path.join(io.data_root(), 'cache', a.run, f'{a.sub}_feu3.npz'))
    ev = d['evwf']
    proxy = ev[:, 12:80].max(1) - ev[:, 12:80].min(1)
    m = match(a.run, a.sub, d['timestamp'], proxy)
    print({k: v for k, v in m.items() if k != 'e10'})
    print(np.round(m['e10']).astype(int) if np.isfinite(m['e10']).all() else m['e10'])


if __name__ == '__main__':
    main()
