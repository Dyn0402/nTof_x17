#!/usr/bin/env python
"""ntofdaq_inventory.py -- what the n_TOF DAQ recorded of the plein board's strips on 3 Dec 2025 (MGAS).

Logbook, 3 Dec 2025 (between DREAM runs 67 and 68): "Removing Y1 of plein (5, 6) and connecting to nTof daq.
Use the middle 8 strips". The n_TOF measurement EAR2/X17_TEST has an 8-channel detector 'MGAS' (S014 card)
in runs 222708-222715 (3 Dec, 17:27-18:36 CET). This script:

  1. lists every X17_TEST run of 25 Nov - 5 Dec 2025 with its stream1 size on EOS (via XRootD);
  2. reads the MODH of each MGAS run (sample rate, full scale, threshold, window);
  3. reads one stream1 file per MGAS run (or the first 400 MB of a big one), event by event, and records per
     event the PKUP flash amplitude and, per MGAS channel, the baseline, the minimum and the area of the
     always-kept 0-30 us block, and the number of zero-suppressed blocks;
  4. builds the mean MGAS waveform over 0-30 us for pulses with beam (first mean pulse).

Run with the project venv (it needs numpy and the XRootD bindings, which live in ~/.venvs/xrd: so the
XRootD part runs as a subprocess of that python).
    ../../../.venv/bin/python ntofdaq_inventory.py
Outputs: results/ntofdaq_runs.csv, results/ntofdaq_mgas_events.csv, results/ntofdaq_mgas_config.csv,
         $WORK_DATA/.../nov25/out/ntofdaq/mgas_mean_pulse.png, cache of the read heads in .../nov25/ntofdaq/.
"""
import os
import pathlib
import struct
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path.home() / 'PycharmProjects/nTof_x17_DAQ/stream1_monitor'))
from ntof_raw import iter_banks, parse_acqc, parse_eveh  # noqa: E402

import nov_io as io  # noqa: E402

XRD_PY = os.path.expanduser('~/.venvs/xrd/bin/python')
B = '/eos/experiment/ntof/DAQ/2025/EAR2/X17_TEST'
D = os.path.join(io.BASE, 'ntofdaq')
os.makedirs(D, exist_ok=True)
MGAS_RUNS = [222708, 222709, 222710, 222712, 222713, 222714, 222715]
HEAD_BYTES = 400_000_000

LIST_SRC = r'''
import sys, time, json
from XRootD import client
from XRootD.client.flags import DirListFlags
fs = client.FileSystem('root://eospublic.cern.ch')
B = sys.argv[1]
st, l = fs.dirlist(B, DirListFlags.STAT)
out = []
for e in sorted(l, key=lambda e: e.name):
    r = e.name
    st1, l1 = fs.dirlist(f'{B}/{r}/stream1', DirListFlags.STAT)
    files = sorted([(x.name, x.statinfo.size) for x in (l1 or [])])
    out.append(dict(run=int(r), mtime=time.strftime('%Y-%m-%d %H:%M', time.gmtime(e.statinfo.modtime)),
                    n_files=len(files), gb=sum(s for _, s in files) / 1e9, files=files))
print(json.dumps(out))
'''

GET_SRC = r'''
import sys
from XRootD import client
src, dst, nmax = sys.argv[1], sys.argv[2], int(sys.argv[3])
f = client.File(); st, _ = f.open('root://eospublic.cern.ch/' + src)
assert st.ok, st.message
st, info = f.stat(); size = info.size
n = min(size, nmax); off = 0
with open(dst, 'wb') as out:
    while off < n:
        st, data = f.read(off, min(64 << 20, n - off)); out.write(data); off += len(data)
f.close(); print(size)
'''


def list_runs():
    import json
    r = subprocess.run([XRD_PY, '-c', LIST_SRC, B], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def get_head(run, fname, nbytes):
    dst = os.path.join(D, f'{fname}.head{nbytes // 1_000_000}MB')
    if not os.path.exists(dst):
        subprocess.run([XRD_PY, '-c', GET_SRC, f'{B}/{run}/stream1/{fname}', dst, str(nbytes)], check=True)
    return dst


def modh_records(payload):
    n = struct.unpack_from('<I', payload, 0)[0]
    out = []
    for i in range(n):
        b = 4 + i * 88
        name = payload[b:b + 4].decode('ascii', 'replace').strip(' \t\r\n\x00')
        ch, card = struct.unpack_from('<I4s', payload, b + 4)
        fl = struct.unpack_from('<19f', payload, b + 12)
        ii = struct.unpack_from('<19I', payload, b + 12)
        out.append(dict(det=name, chan=ch, card=card.decode(), sample_rate_MHz=fl[1], n_samples_flash=ii[11],
                        full_scale_mV=fl[3], threshold_mV=fl[7]))
    return out


def scan_file(path, run):
    rows, cfg = [], []
    waves = {}
    cur = None
    for _o, tag, _v, pay in iter_banks(path):
        if tag == 'MODH':
            cfg = [dict(run=run, **r) for r in modh_records(pay) if r['det'] in ('MGAS', 'PKUP')]
        elif tag == 'EVEH':
            ev = parse_eveh(pay)
            cur = dict(run=run, event=ev['event'])
            rows.append(cur)
        elif tag == 'ACQC' and cur is not None:
            det, ch, blks = parse_acqc(pay, with_samples=True)
            det = str(det).strip(' \t\r\n\x00')
            if det == 'PKUP':
                x = blks[0][1].astype(float)
                cur['pkup_min'] = x.min() - np.median(x[:200])
                cur['pkup_max'] = x.max() - np.median(x[:200])
            if det != 'MGAS':
                continue
            s0, x = blks[0]
            x = x.astype(np.float64)
            n = len(x)
            base = np.median(x[-5000:]) if n > 6000 else np.median(x)
            cur[f'm{ch}_base'] = base
            cur[f'm{ch}_min'] = x.min() - base
            cur[f'm{ch}_max'] = x.max() - base
            cur[f'm{ch}_n'] = n
            cur[f'm{ch}_nblk'] = len(blks)
            cur[f'm{ch}_rail'] = int((x <= -32768).sum() + (x >= 32767).sum())
            w = x[:min(n, 30000)] - base
            waves.setdefault(ch, []).append((cur['event'], w))
    return rows, cfg, waves


def main():
    runs = list_runs()
    rows = []
    for r in runs:
        rows.append(dict(run=r['run'], dir_mtime_utc=r['mtime'], n_files=r['n_files'], stream1_GB=round(r['gb'], 3)))
    pd.DataFrame(rows).to_csv(os.path.join(io.results_dir(), 'ntofdaq_runs.csv'), index=False)
    byrun = {r['run']: r for r in runs}
    allev, allcfg, mean = [], [], {}
    for run in MGAS_RUNS:
        files = byrun[run]['files']
        # the smallest-index file that is not tiny
        fname, size = sorted(files, key=lambda f: int(f[0].split('_')[1]))[0]
        path = get_head(run, fname, HEAD_BYTES)
        ev, cfg, waves = scan_file(path, run)
        for e in ev:
            e['file'] = fname
            e['bytes_read'] = os.path.getsize(path)
            e['file_size'] = size
        allev += ev
        allcfg += cfg
        mean[run] = waves
        print(run, fname, size / 1e6, 'MB; events read', len(ev))
    ev = pd.DataFrame(allev)
    ev.to_csv(os.path.join(io.results_dir(), 'ntofdaq_mgas_events.csv'), index=False)
    pd.DataFrame(allcfg).to_csv(os.path.join(io.results_dir(), 'ntofdaq_mgas_config.csv'), index=False)
    np.save(os.path.join(D, 'mgas_waves.npy'), mean, allow_pickle=True)
    with pd.option_context('display.width', 250, 'display.max_columns', 80, 'display.max_rows', 300):
        print(pd.DataFrame(allcfg).drop_duplicates(subset=['run', 'det', 'sample_rate_MHz', 'full_scale_mV',
                                                          'threshold_mV']).to_string())
        cols = ['run', 'event', 'pkup_min', 'pkup_max'] + [c for c in ev.columns if c.endswith('_min') and c.startswith('m')]
        print(ev[cols].round(0).to_string())


if __name__ == '__main__':
    main()
