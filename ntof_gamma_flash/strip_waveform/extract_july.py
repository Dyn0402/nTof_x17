#!/usr/bin/env python3
"""Extract the July micromegas runs (224302, 224325, 224327) at full sample resolution.

Reads the stream1 raw copied from /eos/experiment/ntof/data/x17/mm_raw_2026-07/<run>/stream1/
to <data>/raw_2026-07/<run>/ and writes <data>/july/mm_<run>.npz with, per bunch:

  bunch, wall (HHMMSS, 1YYMMDD)
  <ch>_flash   (n_bunch, 30000) int16  raw codes of the un-suppressed block, for MMA and MMB
  <ch>_base    median of the first 2 us of that block
  aux_win      (n_bunch, n_aux, 5000) int16 raw codes, 10-15 us, of PKUP/WALL/RAMP/SILI
  pkup         (peak above baseline, argmax sample) of PKUP's flash block
  zs_<ch>      zero-suppressed blocks: ev, tof0 (block start minus 259), n, n_fill,
               peak (counts below block median), peak_tof, integral (counts*ns), base
  zsw_<ch>     (n_zs, 600) int16 deviation (base - code), sample 0 = tof0, zero-padded

Sample semantics from ntof_raw.py: signed int16, ZS fill -32768, 259 pre-samples,
1 sample = 1 ns, flash block starts at tof 0.

usage: extract_july.py [--data DIR] [--jobs N] RUN [RUN ...]
"""
import argparse
import glob
import os
import pathlib
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(pathlib.Path.home() / 'PycharmProjects/nTof_x17_DAQ/stream1_monitor'))
from ntof_raw import iter_banks, parse_acqc, parse_eveh, ZS_FILL_CODE, PRE_SAMPLES  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import data_dir  # noqa: E402

TRACE_NS = 30_000
MM = ('MMA', 'MMB')
AUX = ('PKUP', 'WALL', 'RAMP', 'SILI')
AUX_LO, AUX_HI = 10_000, 15_000
ZSW = 600


def clean(det):
    return str(det).strip(' \t\r\n\x00')


def process(path):
    bunch, wall = [], []
    flash = {c: {} for c in MM}
    base = {c: {} for c in MM}
    aux = {}
    pk = {}
    zs = {c: [] for c in MM}
    zsw = {c: [] for c in MM}
    cur = -1
    for _off, tag, _ver, payload in iter_banks(path):
        if tag == 'EVEH':
            w = parse_eveh(payload)['words']
            bunch.append(w[1])
            wall.append((w[3], w[4]))
            cur = len(bunch) - 1
        elif tag == 'ACQC' and cur >= 0:
            det = clean(payload[0:4].decode('ascii', 'replace'))
            if det not in MM and det not in AUX:
                continue
            _d, _c, blks = parse_acqc(payload, with_samples=True)
            for start, s in blks:
                if det in AUX:
                    if start == 0:
                        w_ = np.full(AUX_HI - AUX_LO, ZS_FILL_CODE, np.int16)
                        seg = s[AUX_LO:AUX_HI]
                        w_[:len(seg)] = seg
                        aux[(cur, det)] = w_
                        if det == 'PKUP':
                            a = s.astype(np.int32)
                            b = float(np.median(a[:2000]))
                            dv = a - b
                            pk[cur] = (float(dv.max()), int(np.argmax(dv)))
                    continue
                if start == 0:
                    keep = np.full(TRACE_NS, ZS_FILL_CODE, np.int16)
                    n = min(len(s), TRACE_NS)
                    keep[:n] = s[:n]
                    flash[det][cur] = keep
                    base[det][cur] = float(np.median(s[:2000].astype(np.int32)))
                else:
                    a = s.astype(np.int32)
                    fill = a <= ZS_FILL_CODE
                    good = a[~fill]
                    if good.size < 8:
                        continue
                    b = float(np.median(good))
                    d = np.where(fill, 0, b - a)
                    tof0 = int(start) - PRE_SAMPLES
                    pi = int(np.argmax(d))
                    zs[det].append((cur, tof0, len(s), int(fill.sum()), float(d[pi]),
                                    tof0 + pi, float(d.sum()), b))
                    ww = np.zeros(ZSW, np.int16)
                    m = min(ZSW, len(d))
                    ww[:m] = np.clip(d[:m], -32768, 32767)
                    zsw[det].append(ww)
    nb = len(bunch)
    out = dict(bunch=np.asarray(bunch, np.int64), wall=np.asarray(wall, np.int64))
    for c in MM:
        f = np.full((nb, TRACE_NS), ZS_FILL_CODE, np.int16)
        bb = np.full(nb, np.nan)
        for k, v in flash[c].items():
            f[k] = v
            bb[k] = base[c][k]
        out[f'{c}_flash'] = f
        out[f'{c}_base'] = bb
        out[f'zs_{c}'] = np.asarray(zs[c], np.float64).reshape(-1, 8)
        out[f'zsw_{c}'] = np.asarray(zsw[c], np.int16).reshape(-1, ZSW)
    aw = np.full((nb, len(AUX), AUX_HI - AUX_LO), ZS_FILL_CODE, np.int16)
    for (k, det), v in aux.items():
        aw[k, AUX.index(det)] = v
    out['aux_win'] = aw
    out['aux_names'] = np.array(AUX)
    p = np.full((nb, 2), np.nan)
    for k, v in pk.items():
        p[k] = v
    out['pkup'] = p
    return out


def merge(parts):
    out = {}
    off = 0
    for p in parts:
        nb = len(p['bunch'])
        for k, v in p.items():
            if k == 'aux_names':
                out[k] = v
                continue
            if k.startswith('zs_') and len(v):
                v = v.copy()
                v[:, 0] += off
            out.setdefault(k, []).append(v)
        off += nb
    return {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--data')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    D = data_dir(a.data)
    (D / 'july').mkdir(exist_ok=True)
    for run in a.runs:
        files = sorted(glob.glob(str(D / 'raw_2026-07' / run / '*.raw.finished')),
                       key=lambda f: int(os.path.basename(f).split('_')[1]))
        with Pool(a.jobs) as pool:
            parts = pool.map(process, files)
        out = merge(parts)
        np.savez(D / 'july' / f'mm_{run}.npz', **out)
        print(run, len(files), 'files', len(out['bunch']), 'bunches',
              {c: len(out[f'zs_{c}']) for c in MM}, flush=True)


if __name__ == '__main__':
    main()
