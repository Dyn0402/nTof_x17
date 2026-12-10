#!/usr/bin/env python3
"""
mm_tagged.py -- the response of every wall SiPM to MM-tagged particles, sub-run by sub-run,
over the pass-1 production period (27 July - 10 August).

    python -m ntof_sipm_aging.mm_tagged

Sample.  One gated MM track in its arm (``n_trk == 1``), more than 10 ms after the flash,
|tan| < 0.5 in both views, the arm's plastic fired (so the particle crossed the wall), and
both ends of the wall group that fired hardest above zero and not saturated.  The group is
the one with the largest top+bottom sum.

Observable.  For each end e of group g, ``y = ln(a_e * cos(theta))``: the amplitude per unit
path.  The light reaching an end depends on where along the bar the particle crossed
(attenuation), so each track's ``y`` is compared with the campaign median of its own
(arm, group, end, 50 mm bin of v at the wall).  The residual is position-free.  Its median per
sub-run, per channel, is that channel's response relative to the campaign, in ln units
(0.01 = 1 %).

Arm B has no angle in pass 1: cos = 1 and v at the wall = v at the strips.  A constant
mix of angles cancels in the residual; only a change of the angle mix would not.

Two samples:

``all``       every selected track.  The arm's own trigger needs the wall-group sum above a
              threshold, which truncates the low side.  A gain change still moves the
              median, by slightly less than the change on groups well above threshold.  On a
              weak group (WALD g4, MIP sum ~44 mV against a 37 mV threshold) the median follows
              the threshold, not the gain.
``unbiased``  tracks on events where another arm satisfied the (emulated) hardware trigger
              (``other_hw``): this arm's wall played no part in the trigger.

Writes ``OUT/mm/residuals_subrun.csv`` (per sub-run x channel x sample) and
``OUT/mm/residuals_run.csv`` (per DREAM run).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ntof_sipm_aging.common import ARMS, L_WALL, STACK, V_BINS, cum_protons_at, out_dir, subrun_times  # noqa: E402

LATE_NS = 10e6
TAN_MAX = 0.5
COLS = (['subrun', 'arm', 'n_trk', 't_since_flash_ns', 'tan_raw_x', 'tan_v_raw', 'v_mm', 'other_hw',
         'p1_amp_on', 'p2_amp_on']
        + [f'w{i}_amp_on' for i in range(1, 9)] + [f'w{i}_sat_on' for i in range(1, 9)])


def run_of(f: Path) -> int:
    return int(f.stem.split('_')[-1])


def tracks() -> pd.DataFrame:
    """Selected tracks, long format: one row per (track, end) of the fired group."""
    parts = []
    for f in sorted(STACK.glob('stack_run_*.parquet'), key=run_of):
        d = pd.read_parquet(f, columns=COLS)
        d = d[(d.n_trk == 1) & (d.t_since_flash_ns > LATE_NS)]
        d = d[(np.fmax(d.p1_amp_on.fillna(0), d.p2_amp_on.fillna(0)) > 0).to_numpy()]
        A = np.stack([d[f'w{i}_amp_on'].fillna(0).to_numpy() for i in range(1, 9)], 1)
        S = np.stack([d[f'w{i}_sat_on'].fillna(False).to_numpy().astype(bool) for i in range(1, 9)], 1)
        g = (A[:, 0::2] + A[:, 1::2]).argmax(1)
        n = np.arange(len(d))
        a1, a2 = A[n, 2 * g], A[n, 2 * g + 1]
        sat = S[n, 2 * g] | S[n, 2 * g + 1]
        isB = (d.arm.astype(str) == 'B').to_numpy()
        tx = np.where(isB, 0.0, d.tan_raw_x.to_numpy(float))
        tv = np.where(isB, 0.0, d.tan_v_raw.to_numpy(float))
        ok = (a1 > 0) & (a2 > 0) & ~sat & (np.abs(tx) < TAN_MAX) & (np.abs(tv) < TAN_MAX)
        cos = 1.0 / np.sqrt(1 + tx ** 2 + tv ** 2)
        vw = d.v_mm.to_numpy(float) + L_WALL * tv
        base = pd.DataFrame(dict(run=run_of(f), subrun=d.subrun.astype(str).to_numpy(),
                                 arm=d.arm.astype(str).to_numpy(), g=g, v=vw,
                                 unb=d.other_hw.to_numpy(bool)))[ok]
        for e, a in ((1, a1), (2, a2)):
            parts.append(base.assign(end=e, y=np.log(a[ok] * cos[ok])))
        print(f'{f.name}: {ok.sum():,} tracks', flush=True)
    T = pd.concat(parts, ignore_index=True)
    T['vb'] = np.clip(np.digitize(T.v, V_BINS) - 1, 0, len(V_BINS) - 2)
    return T


def residuals(T: pd.DataFrame) -> pd.DataFrame:
    key = ['arm', 'g', 'end', 'vb']
    ref = T.groupby(key).y.transform('median')
    T = T.assign(r=T.y - ref)
    return T


def summarise(T: pd.DataFrame, by: list) -> pd.DataFrame:
    rows = []
    for sample, x in (('all', T), ('unbiased', T[T.unb])):
        G = x.groupby(by + ['arm', 'g', 'end'])
        s = G.r.agg(['median', 'size', 'std']).reset_index()
        s['err'] = 1.2533 * s['std'] / np.sqrt(s['size'])
        s['sample'] = sample
        rows.append(s.rename(columns={'median': 'resid', 'size': 'n'}))
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    out = out_dir('mm')
    T = residuals(tracks())
    st = subrun_times()
    S = summarise(T, ['run', 'subrun'])
    S = S.merge(st[['run', 'subrun', 't', 'ntof_run']], on=['run', 'subrun'], how='left')
    S['cum_protons'] = cum_protons_at(S.t.fillna(S.t.min()))
    S.to_csv(out / 'residuals_subrun.csv', index=False)
    R = summarise(T, ['run'])
    rt = st.groupby('run').t.agg(['min', 'max']).reset_index()
    rt['t'] = rt['min'] + (rt['max'] - rt['min']) / 2
    R = R.merge(rt[['run', 't']], on='run', how='left')
    R['cum_protons'] = cum_protons_at(R.t)
    R.to_csv(out / 'residuals_run.csv', index=False)
    # the reference itself: campaign median amplitude per channel (bar centre, |v| < 50 mm)
    c = T[(T.v.abs() < 50)].groupby(['arm', 'g', 'end']).y.median().apply(np.exp).rename('a_mip_mV')
    c.reset_index().to_csv(out / 'channel_reference.csv', index=False)
    print(f'wrote {out}/residuals_subrun.csv ({len(S):,} rows), residuals_run.csv, channel_reference.csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
