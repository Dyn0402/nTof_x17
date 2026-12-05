#!/usr/bin/env python
"""summarize.py -- decode the FEU-5 (Micromegas) .fdf files of a run and reduce them to a per-event cache.

    ../../../.venv/bin/python summarize.py 80 84 ...  [--force] [--feu 5]

For each local .fdf file of the run (fetched by fetch.py) the DREAM decoder is run once (ROOT file kept in
$WORK_DATA/.../nov25/dec/), the cube [event, channel(448), sample] is loaded and reduced.

Baseline. The flash onset sample t_on is found from the run's mean waveform (first sample above 20 % of the
maximum excursion, minus 2). If at least 8 samples precede it, the per-event, per-channel baseline is the
median of samples [0, t_on - 1). Otherwise (runs with the flash at the start of the window) the baseline is
the median of the last 15 % of the window, and the pedestal from the .prg of the most recent pedestal run is
stored alongside for comparison.

Stored per event and channel: base, base_prg, peak (max of wf-base after t_on-2), tpk, area3 (sum of wf-base
over [t_on-2, t_on-2+3 us), in ADC*ns), area_all (to the end of the window, ADC*ns), nrail (samples >= 4090),
nlow (samples <= 5), first rail sample. Per event and connector: the mean waveform (wf-base) [ev, 7, ns].
Per channel: the event-mean waveform [ns, 448]. eventId, timestamp (10 ns ticks), file index.
Cache: $WORK_DATA/nTof_x17/gamma_flash/earlier/nov25/cache/run_<N>.npz
"""
import argparse
import os

import numpy as np

import nov_io as io

RAIL = 4090


def onset(m, dt):
    """m: channel-mean, event-mean waveform minus a rough baseline."""
    mx = np.max(m)
    if mx <= 0:
        return 0
    i = int(np.argmax(m > 0.2 * mx))
    return max(i - 2, 0)


def reduce_cube(cube, dt, t_on, ns_int, ped_prg):
    nev, nch, ns = cube.shape
    c = cube.astype(np.float32)
    if t_on >= 9:
        base = np.median(c[:, :, :t_on - 1], axis=2)
        base_mode = 'pre'
    else:
        base = np.median(c[:, :, int(0.85 * ns):], axis=2)
        base_mode = 'late'
    s = c - base[:, :, None]
    a0 = max(t_on - 2, 0)
    a1 = min(a0 + ns_int, ns)
    w = s[:, :, a0:]
    rail = cube >= RAIL
    anyrail = rail.any(axis=2)
    first_rail = np.where(anyrail, rail.argmax(axis=2), -1).astype(np.int16)
    out = dict(
        base=base.astype(np.float32),
        peak=w.max(axis=2).astype(np.float32),
        tpk=(w.argmax(axis=2) + a0).astype(np.int16),
        area3=(s[:, :, a0:a1].sum(axis=2) * dt).astype(np.float32),
        area_all=(w.sum(axis=2) * dt).astype(np.float32),
        nrail=rail.sum(axis=2).astype(np.int16),
        nlow=(cube <= 5).sum(axis=2).astype(np.int16),
        first_rail=first_rail,
        conn_wf=np.stack([s[:, k * 64:(k + 1) * 64].mean(axis=1) for k in range(nch // 64)], axis=1).astype(np.float32),
        ch_sum=s.sum(axis=0).T.astype(np.float64),  # [ns, nch]
    )
    return out, base_mode


def summarize(run, feu=5, force=False):
    path = os.path.join(io.cache_dir(), f'run_{run}.npz' if feu == 5 else f'run_{run}_feu{feu}.npz')
    if os.path.exists(path) and not force:
        return path
    rt = io.runtable()
    dt = float(rt.loc[run, 'dt_ns'])
    files = io.fdf_files(run, feu)
    if not files:
        raise FileNotFoundError(f'no fdf for run {run}')
    ped_prg = io.prg_pedestal(run, feu)
    parts = []
    t_on = None
    for f in files:
        r = io.load_root(io.decode(f))
        if r is None:
            continue
        cube, eid, ts, good = r
        if t_on is None:
            ped0 = ped_prg if ped_prg is not None else np.median(cube[:, :, -50:], axis=(0, 2))
            m = (cube.astype(np.float32).mean(axis=0) - ped0[:cube.shape[1], None]).mean(axis=0)
            m = m - np.median(m)
            t_on = onset(m, dt)
            ns_int = int(round(3000 / dt))
        for i0 in range(0, len(eid), 150):
            sl = slice(i0, i0 + 150)
            red, mode = reduce_cube(cube[sl], dt, t_on, ns_int, ped_prg)
            red.update(eventId=eid[sl], timestamp=ts[sl], good=good[sl],
                       fileidx=np.full(len(eid[sl]), io.file_index(f), np.int16))
            parts.append(red)
        print(f'run {run} {os.path.basename(f)}: {len(eid)} events, t_on={t_on}, baseline={mode}')
    out = {}
    for k in parts[0]:
        if k == 'ch_sum':
            out['ch_mean'] = (sum(p[k] for p in parts) / sum(len(p['eventId']) for p in parts)).astype(np.float32)
        else:
            out[k] = np.concatenate([p[k] for p in parts])
    out.update(run=run, dt=dt, t_on=t_on, base_mode=mode, nch=parts[0]['base'].shape[1],
               ped_prg=ped_prg if ped_prg is not None else np.full(out['base'].shape[1], np.nan),
               gain_fC=float(rt.loc[run, 'gain_fC']), samples=int(rt.loc[run, 'samples']))
    np.savez_compressed(path, **out)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', type=int)
    ap.add_argument('--feu', type=int, default=5)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    for r in a.runs:
        try:
            print(summarize(r, a.feu, a.force))
        except FileNotFoundError as e:
            print('skip', e)


if __name__ == '__main__':
    main()
