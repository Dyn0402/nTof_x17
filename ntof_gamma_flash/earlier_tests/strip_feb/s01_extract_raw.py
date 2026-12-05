#!/usr/bin/env python
"""s01_extract_raw.py RUN [NPROC] -- stream every stream1 file of an MGAS raw run (223009, 223011) from EOS
and keep, per bunch, what the strip analysis needs. Output: $WORK_DATA/.../strip_feb/ext/<run>/f<N>.npz.

Per bunch:
  meta   event, t_ns (UTC ns), user (TOF_26 = dedicated, EAST* = parasitic)
  PKUP   baseline, peak sample, parabolic peak time, amplitude, area +-50 ns
  MGAS1..4  samples 0..30000 of the always-kept block (int16, 1 ns/sample)
  MGAS1, MGAS4 (100-us blocks)  samples 30000..100000 averaged in 10-ns bins
  MGAS1..4 zero-suppressed blocks after the first: start time (ns, pre-samples removed), n, min, t_min, max, sum
  WALL2..11, SILI1..4  samples 10500..13500 of the first block (int16), for the gamma-flash leading edge
"""
import os, sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rawio import list_files, read_bytes, iter_events_bytes

W = os.environ.get('WORK_DATA', '/media/ucla/work')
OUT = f'{W}/nTof_x17/gamma_flash/earlier/strip_feb/ext'
PRE = 259
SCINT = [('WALL', c) for c in range(2, 12)] + [('SILI', c) for c in range(1, 5)]


def do_file(args):
    run, name = args
    idx = int(name.split('_')[1])
    out = f'{OUT}/{run}/f{idx:03d}.npz'
    if os.path.exists(out):
        return out, -1
    buf = read_bytes(run, name)
    rec = {k: [] for k in ['event', 't_ns', 'user', 'pk_base', 'pk_i', 'pk_t', 'pk_amp', 'pk_area']}
    mg = {c: [] for c in range(1, 5)}
    mgl = {1: [], 4: []}
    zs = {c: [] for c in range(1, 5)}
    sc = {k: [] for k in SCINT}
    for ev in iter_events_bytes(buf):
        ch = ev['channels']
        if ('PKUP', 1) not in ch or any(('MGAS', c) not in ch for c in range(1, 5)):
            continue
        rec['event'].append(ev['event']); rec['t_ns'].append(ev['t_ns']); rec['user'].append(ev['user'])
        x = ch[('PKUP', 1)][0][1].astype(np.float64)
        b = np.median(x[:10000]); y = x - b; i = int(np.argmax(y[:30000]))
        a, c0, d = y[i - 1], y[i], y[i + 1]
        den = a - 2 * c0 + d
        rec['pk_base'].append(b); rec['pk_i'].append(i)
        rec['pk_t'].append(i + (0.5 * (a - d) / den if den != 0 else 0.0))
        rec['pk_amp'].append(c0); rec['pk_area'].append(y[i - 50:i + 50].sum())
        for c in range(1, 5):
            blocks = ch[('MGAS', c)]
            s0, x0 = blocks[0]
            v = np.zeros(30000, np.int16); n = min(30000, len(x0)); v[:n] = x0[:n]
            mg[c].append(v)
            if c in mgl:
                l = np.full(7000, np.nan, np.float32)
                if len(x0) >= 100000:
                    l[:] = x0[30000:100000].astype(np.float32).reshape(7000, 10).mean(1)
                mgl[c].append(l)
            rows = []
            for s, xb in blocks[1:]:
                xb = xb.astype(np.float64)
                j = int(np.argmin(xb))
                rows.append((ev['event'], s - PRE, len(xb), xb.min(), s - PRE + j, xb.max(), xb.sum()))
            zs[c].extend(rows)
        for k in SCINT:
            if k in ch:
                x0 = ch[k][0][1]
                v = np.zeros(3000, np.int16); seg = x0[10500:13500]; v[:len(seg)] = seg
            else:
                v = np.zeros(3000, np.int16)
            sc[k].append(v)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save = {k: np.array(v) for k, v in rec.items()}
    for c in range(1, 5):
        save[f'mg{c}'] = np.array(mg[c]); save[f'zs{c}'] = np.array(zs[c], dtype=np.float64).reshape(-1, 7)
    for c in mgl:
        save[f'mgl{c}'] = np.array(mgl[c])
    for k in SCINT:
        save[f'{k[0]}{k[1]}'] = np.array(sc[k])
    tmp = out + '.tmp.npz'
    np.savez(tmp, **save)
    os.replace(tmp, out)
    return out, len(rec['event'])


if __name__ == '__main__':
    run = int(sys.argv[1]); nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    names = list_files(run)
    with Pool(nproc) as p:
        for out, n in p.imap_unordered(do_file, [(run, nm) for nm in names]):
            print(out, n, flush=True)
