"""extract.py -- raw-waveform charge of clean single cosmic tracks in run_149 (beam-off, full raw readout).

For every selected pass-1 track (chamber A, C or D) and both views (x, y), it stores per event:
  - the track extent in the strip-map frame, [min, max] of p0 and p0 + w*T (w = fitted transverse speed,
    T = gap / v, the full drift time);
  - per channel (512): the pedestal-subtracted area (sum of the 20 samples, ADC x 60-ns sample), the peak and
    its sample, the saturated channels (raw >= 4090). Pedestal per channel = median over the file's events of
    the per-event median over the 20 samples;
  - the common mode per 64-channel chip and per sample = median of the chip's channels more than 15 mm outside
    the track extent (NaN when fewer than 8 such channels), so the analysis can apply it or not;
  - the summed (pedestal-only) waveform of the strips within 3 and 10 mm of the track extent.
The analysis (analyse.py) builds regions, controls and corrections from these.

    ../../.venv/bin/python extract.py [subrun ...]       (3 worker processes, one per chamber)

Writes $WORK_DATA/nTof_x17/gamma_flash/abs_gain/cache/evt_<sub>_<arm>.parquet.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import ag_io as io

CM_EXCL_MM = 15.0
GAP = {'A': 28.4, 'C': 28.7, 'D': 29.7}   # bench v_ang x T (memory chamber-a-gap-surfaces); range 28.4-31.1
SAT = 4090


def select(tr, arm):
    t = tr[(tr.arm == arm) & tr.gated & (tr.n_cand_x == 1) & (tr.n_cand_y == 1)
           & tr.x_quality_ok & tr.y_quality_ok]
    # one track per chamber per event
    n = tr[tr.arm == arm].groupby('event_id').size()
    t = t[t.event_id.map(n) == 1]
    return t


def view_cube(sub, k, feu):
    cube, eid = io.load_feu(sub, k, feu)
    c = cube.astype(np.float32)
    ped = np.median(np.median(c, axis=1), axis=0)
    return cube, c, ped, eid


def process(args):
    sub, arm = args
    tr = io.tracks(sub)
    sel = select(tr, arm)
    pos_all = io.strip_positions()
    fx, fy = io.FEUS[arm]
    rows, wfs = [], []
    for k in sorted(set(int(s[-3:]) for s in sel.tag)):
        if io.feu_file(sub, k, fx) is None or io.feu_file(sub, k, fy) is None:
            print(sub, arm, k, 'missing files', flush=True)
            continue
        tk = sel[sel.tag.str.endswith(f'_{k:03d}')]
        views = {}
        for v, feu in (('x', fx), ('y', fy)):
            raw, c, ped, eid = view_cube(sub, k, feu)
            # channel noise (CM-subtracted, robust) from 400 random events, for dead/noisy flags
            rng = np.random.default_rng(1)
            ii = rng.choice(len(c), min(400, len(c)), replace=False)
            d = c[ii] - ped
            cm = np.median(d.reshape(len(ii), io.NS, 8, 64), axis=3)
            r = d - np.repeat(cm, 64, axis=2)
            noise = 1.4826 * np.median(np.abs(r - np.median(r, axis=(0, 1))), axis=(0, 1))
            views[v] = dict(raw=raw, c=c, ped=ped, idx={e: i for i, e in enumerate(eid)}, pos=pos_all[feu],
                            noise=noise)
            nd = os.path.join(io.data_root(), 'cache', 'noise')
            os.makedirs(nd, exist_ok=True)
            np.savez(os.path.join(nd, f'{sub}_{k:03d}_feu{feu}.npz'), noise=noise, ped=ped, pos=pos_all[feu],
                     cm_rms=cm.std(axis=(0, 1)))
        for _, t in tk.iterrows():
            rec = dict(sub=sub, k=k, event_id=int(t.event_id), arm=arm)
            for col in ('x_local', 'y_local', 'x_p0', 'y_p0', 'x_w', 'y_w', 'x_t0', 'y_t0', 'x_tan_theta',
                        'y_tan_theta', 'tanx', 'tany', 'd_x', 'd_y', 'd_z', 'drift_len_mm', 'path_len_mm',
                        'drift_railed', 'drift_t_end_ns', 'q_total', 'q_per_len', 'x_q_sum', 'y_q_sum',
                        'x_n_strips', 'y_n_strips', 'chi2dof_x', 'chi2dof_y', 'v_drift_um_ns', 'v_t',
                        'x_q_u90', 'y_q_u90', 'x_cens_frac', 'y_cens_frac', 'in_acceptance'):
                rec[col] = t[col]
            ok = True
            for v in ('x', 'y'):
                V = views[v]
                i = V['idx'].get(int(t.event_id))
                if i is None:
                    ok = False
                    break
                pos = V['pos']
                T = GAP[arm] / (t.v_drift_um_ns / 1000.0)
                p0 = t[f'{v}_p0']
                p1 = p0 + t[f'{v}_w'] * T
                lo, hi = min(p0, p1), max(p0, p1)
                rec[f'{v}_lo'], rec[f'{v}_hi'] = lo, hi
                d = V['c'][i] - V['ped']                     # [NS, NC], pedestal only
                # chip common mode from channels > CM_EXCL_MM outside the track extent
                excl = (pos > lo - CM_EXCL_MM) & (pos < hi + CM_EXCL_MM)
                dc = d.reshape(io.NS, 8, 64)
                ex = excl.reshape(8, 64)
                cm = np.full((io.NS, 8), np.nan, np.float32)
                ncm = np.zeros(8, np.int16)
                for chip in range(8):
                    use = ~ex[chip]
                    ncm[chip] = use.sum()
                    if use.sum() >= 8:
                        cm[:, chip] = np.median(dc[:, chip, use], axis=1)
                rec[f'{v}_cm'] = cm.T.ravel().tolist()            # [chip][sample]
                rec[f'{v}_ncm'] = ncm.tolist()
                rec[f'{v}_area'] = d.sum(axis=0).astype(np.float32).tolist()    # per channel, pedestal only
                rec[f'{v}_peak'] = d.max(axis=0).astype(np.float32).tolist()
                rec[f'{v}_tpeak'] = d.argmax(axis=0).astype(np.int8).tolist()
                rec[f'{v}_sat'] = np.flatnonzero((V['raw'][i] >= SAT).any(axis=0)).tolist()
                reg = (pos >= lo - 10) & (pos <= hi + 10)
                rec[f'{v}_wf10'] = d[:, reg].sum(axis=1).astype(np.float32).tolist()
                reg = (pos >= lo - 3) & (pos <= hi + 3)
                rec[f'{v}_wf3'] = d[:, reg].sum(axis=1).astype(np.float32).tolist()
            if not ok:
                continue
            rows.append(rec)
        del views
        print(sub, arm, k, len(rows), flush=True)
    df = pd.DataFrame(rows)
    out = os.path.join(io.data_root(), 'cache')
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f'evt_{sub}_{arm}.parquet')
    df.to_parquet(p)
    return p, len(df)


def main():
    subs = sys.argv[1:] or ['cosbounce_cos_0000']
    jobs = [(s, a) for s in subs for a in ('A', 'C', 'D')]
    with Pool(3) as pool:
        for p, n in pool.imap_unordered(process, jobs):
            print('wrote', p, n, flush=True)


if __name__ == '__main__':
    main()
