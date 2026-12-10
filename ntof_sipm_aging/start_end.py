#!/usr/bin/env python3
"""
start_end.py -- the beginning of the campaign against its end, SiPM by SiPM, for the status page.

    python -m ntof_sipm_aging.start_end

From the pass-1 scint-stack tables (MM-tagged, the same selection as ``mm_tagged``):

* the MIP-like amplitude spectrum of each SiPM, a*cos(theta), for particles crossing the middle of
  the bar (|v| < 100 mm), in the first days (27-29 July) and the last days (7-10 August);
* the median of each spectrum, and of the group sum (both ends), against the arm's trigger threshold;
* the wall efficiency on events another arm triggered (``other_hw``), so this arm's wall played no
  part in the trigger: of the tracks whose own plastic is above its trigger threshold and that cross the
  middle 400 mm of the bars, the fraction
  whose wall has a group with both ends fired, and the fraction whose best group sum passes the
  wall threshold.  Per arm and per period of ~5 days.

Writes ``OUT/start_end/spectra.csv``, ``medians.csv``, ``efficiency.csv``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ntof_scint_stack.extract import PLAS_THR, WALL_THR  # noqa: E402
from ntof_sipm_aging.common import L_WALL, STACK, out_dir, subrun_times  # noqa: E402

START_END = pd.Timestamp('2026-07-30'), pd.Timestamp('2026-08-07')
EDGES = np.arange(0.0, 92.0, 2.0)
PERIODS = [pd.Timestamp(x) for x in ('2026-07-26', '2026-07-31', '2026-08-04', '2026-08-11')]
COLS = (['subrun', 'arm', 'n_trk', 't_since_flash_ns', 'tan_raw_x', 'tan_v_raw', 'v_mm', 'other_hw',
         'p1_amp_on', 'p2_amp_on'] + [f'w{i}_amp_on' for i in range(1, 9)] + [f'w{i}_sat_on' for i in range(1, 9)])


def main() -> int:
    out = out_dir('start_end')
    st = subrun_times().set_index(['run', 'subrun']).t
    H, sums, eff = {}, [], []
    for f in sorted(STACK.glob('stack_run_*.parquet'), key=lambda p: int(p.stem.split('_')[-1])):
        run = int(f.stem.split('_')[-1])
        d = pd.read_parquet(f, columns=COLS)
        d = d[(d.n_trk == 1) & (d.t_since_flash_ns > 10e6)].copy()
        d['t'] = [st.get((run, s), pd.NaT) for s in d.subrun.astype(str)]
        arm = d.arm.astype(str).to_numpy()
        isB = arm == 'B'
        tx = np.where(isB, 0.0, d.tan_raw_x.to_numpy(float))
        tv = np.where(isB, 0.0, d.tan_v_raw.to_numpy(float))
        cos = 1 / np.sqrt(1 + np.nan_to_num(tx) ** 2 + np.nan_to_num(tv) ** 2)
        vw = d.v_mm.to_numpy(float) + L_WALL * np.nan_to_num(tv)
        A = np.stack([d[f'w{i}_amp_on'].fillna(0).to_numpy() for i in range(1, 9)], 1)
        S = np.stack([d[f'w{i}_sat_on'].fillna(False).to_numpy().astype(bool) for i in range(1, 9)], 1)
        pl = np.fmax(d.p1_amp_on.fillna(0).to_numpy(), d.p2_amp_on.fillna(0).to_numpy())
        G = A[:, 0::2] + A[:, 1::2]
        g = G.argmax(1)
        n = np.arange(len(d))
        a1, a2 = A[n, 2 * g], A[n, 2 * g + 1]
        sat = S[n, 2 * g] | S[n, 2 * g + 1]
        t = d.t.to_numpy()
        period = np.where(t < START_END[0].to_datetime64(), 'start',
                          np.where(t >= START_END[1].to_datetime64(), 'end', ''))
        ok = ((a1 > 0) & (a2 > 0) & ~sat & (pl > 0) & (np.abs(np.nan_to_num(tx)) < 0.5)
              & (np.abs(np.nan_to_num(tv)) < 0.5) & (np.abs(vw) < 100) & (period != ''))
        for e, a in ((1, a1), (2, a2)):
            x = pd.DataFrame(dict(arm=arm[ok], g=g[ok], period=period[ok], y=a[ok] * cos[ok]))
            for k, y in x.groupby(['arm', 'g', 'period']):
                h = np.histogram(y.y, EDGES)[0]
                key = (k[0], k[1], e, k[2])
                H[key] = H.get(key, 0) + h
                sums.append(pd.DataFrame(dict(arm=k[0], g=k[1], end=e, period=k[2], amp=y.y.to_numpy())))
        x = pd.DataFrame(dict(arm=arm[ok], g=g[ok], period=period[ok], s=(a1 + a2)[ok] * cos[ok]))
        sums.append(x.assign(end=0).rename(columns={'s': 'amp'}))
        # efficiency on other-arm triggers
        ot = d.other_hw.to_numpy(bool)
        thr_p = np.array([PLAS_THR[a] for a in arm])
        thr_w = np.array([WALL_THR[a] for a in arm])
        base = ot & (pl >= thr_p) & (np.abs(np.nan_to_num(tx)) < 0.5) & (np.abs(vw) < 200)
        both = ((A[:, 0::2] > 0) & (A[:, 1::2] > 0)).any(1)
        passw = G.max(1) >= thr_w
        pidx = np.digitize(t.astype('datetime64[ns]').astype('int64'),
                           [p.value for p in PERIODS]) - 1
        e = pd.DataFrame(dict(arm=arm, p=pidx, base=base, both=both & base, passw=passw & base))
        eff.append(e[e.base].groupby(['arm', 'p']).agg(n=('base', 'size'), both=('both', 'sum'),
                                                       passw=('passw', 'sum')).reset_index())
        print(f'{f.name}: {ok.sum():,} start/end tracks', flush=True)
    rows = [dict(arm=a, g=g, end=e, period=p, **{f'b{i}': int(v) for i, v in enumerate(h)})
            for (a, g, e, p), h in sorted(H.items())]
    pd.DataFrame(rows).to_csv(out / 'spectra.csv', index=False)
    X = pd.concat(sums, ignore_index=True)
    M = X.groupby(['arm', 'g', 'end', 'period']).amp.agg(['median', 'size']).reset_index()
    M['err'] = 0
    for i, r in M.iterrows():
        a = X[(X.arm == r.arm) & (X.g == r.g) & (X.end == r.end) & (X.period == r.period)].amp.to_numpy()
        M.loc[i, 'err'] = 1.2533 * np.std(a) / np.sqrt(len(a))
    M['thr'] = M.arm.map(WALL_THR)
    M.to_csv(out / 'medians.csv', index=False)
    E = pd.concat(eff).groupby(['arm', 'p']).sum().reset_index()
    E = E[(E.p >= 0) & (E.p < len(PERIODS) - 1)]
    E['from'] = [PERIODS[p].date().isoformat() for p in E.p]
    E['to'] = [(PERIODS[p + 1] - pd.Timedelta('1D')).date().isoformat() for p in E.p]
    E['eff_both'] = E.both / E.n
    E['eff_pass'] = E.passw / E.n
    E['err'] = np.sqrt(E.eff_both * (1 - E.eff_both) / E.n)
    E.to_csv(out / 'efficiency.csv', index=False)
    print(M.round(2).to_string())
    print(E.round(4).to_string())
    return 0


if __name__ == '__main__':
    sys.exit(main())
