#!/usr/bin/env python3
"""
export_site.py -- freeze the SiPM-wall study into one JSON for the CERN site's status page.

    python -m ntof_sipm_aging.export_site [--site ~/PycharmProjects/dylan-cern-site]

Reads the products of ``ntof_side``, ``mm_tagged``, ``trends`` and ``start_end`` under ``OUT`` and writes
``<site>/data/x17-sipm.json``, which ``js/x17-sipm.js`` draws (page ``/x17/sipm.html``).  Run it again after
any of those changes, then build and deploy the site.

Every SiPM is keyed ``<wall><ch>``, ch = 1..8; channels 2g-1 and 2g are the two ends of group g.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ntof_scint_stack.extract import WALL_THR  # noqa: E402
from ntof_sipm_aging.common import ARMS, OUT  # noqa: E402

DRIFT = {'C2', 'D7'}
NOISY_START = {'B8', 'D5'}
# Total protons of the campaign (run inventory, 1 Jul - 10 Aug): the dose of "one more campaign like this one".
CAMPAIGN_P = 4.33


def r(x, n=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, n) if np.isfinite(x) else None


def daily_bars():
    """Trigger-free per-end response per day, % relative to 17-18 July (as make_figures.ends_trend)."""
    B = pd.read_csv(OUT / 'ntof' / 'bars_run.csv', parse_dates=['t'])
    B = B[(B.window == 'late') & B.t.notna()]
    L = pd.concat([B.assign(ch=2 * B.g + e, y=B[f'ln_e{e}'])[['t', 'arm', 'ch', 'y']] for e in (1, 2)])
    L['day'] = L.t.dt.floor('D')
    D = L.groupby(['arm', 'ch', 'day']).y.median().reset_index()
    ref = D[D.day < '2026-07-19'].groupby(['arm', 'ch']).y.median().rename('ref')
    D = D.join(ref, on=['arm', 'ch'])
    D['pct'] = 100 * (np.exp(D.y - D.ref) - 1)
    days = sorted(D.day.unique())
    out = {}
    for (arm, ch), x in D.groupby(['arm', 'ch']):
        s = x.set_index('day').pct
        out[f'{arm}{ch}'] = [r(s.get(d), 2) for d in days]
    return [pd.Timestamp(d).strftime('%Y-%m-%d') for d in days], out


def daily_mm():
    """MM-tagged residual per day, % relative to 27-28 July."""
    R = pd.read_csv(OUT / 'mm' / 'residuals_run.csv', parse_dates=['t'])
    R = R[(R['sample'] == 'all') & R.t.notna() & (R.err > 0)]
    R['ch'] = 2 * R.g + R.end
    R['day'] = R.t.dt.floor('D')
    R['w'] = 1 / R.err ** 2
    R['wy'] = R.w * R.resid
    D = R.groupby(['arm', 'ch', 'day'])[['w', 'wy']].sum().reset_index()
    D['y'] = D.wy / D.w
    ref = D[D.day < '2026-07-29'].groupby(['arm', 'ch']).y.mean().rename('ref')
    D = D.join(ref, on=['arm', 'ch'])
    D['pct'] = 100 * (np.exp(D.y - D.ref) - 1)
    days = sorted(D.day.unique())
    out = {}
    for (arm, ch), x in D.groupby(['arm', 'ch']):
        s = x.set_index('day').pct
        out[f'{arm}{ch}'] = [r(s.get(d), 2) for d in days]
    return [pd.Timestamp(d).strftime('%Y-%m-%d') for d in days], out


def noise_series():
    N = pd.read_csv(OUT / 'trends' / 'noise_table.csv', parse_dates=['t'])
    Q = N[N.quiet & N.t.notna()].copy()
    runs = Q.groupby('run').agg(t=('t', 'first'), phi=('cum_protons', 'first'), floor=('floor_mV', 'first'),
                                liq=('liq_mV', 'first'), epoch=('epoch', 'first')).reset_index()
    P = Q.pivot_table(index='run', columns=['arm', 'ch'], values='noise_mV')
    out = {
        'run': runs.run.tolist(),
        't': runs.t.dt.strftime('%Y-%m-%dT%H:%M').tolist(),
        'phi': [r(x / 1e18, 3) for x in runs.phi],
        'epoch': runs.epoch.astype(int).tolist(),
        'floor': [r(x, 4) for x in runs.floor],
        'liq': [r(x, 4) for x in runs.liq],
        'rms': {f'{a}{c}': [r(x, 4) for x in P[(a, c)].reindex(runs.run)] for a, c in P.columns},
    }
    return out, Q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--site', type=Path, default=Path.home() / 'PycharmProjects' / 'dylan-cern-site')
    a = ap.parse_args()

    bars = pd.read_csv(OUT / 'trends' / 'bars_fits.csv')
    bars = bars[bars.quantity.str.startswith('end')].copy()
    bars['ch'] = bars.channel.astype(int)
    ratio = pd.read_csv(OUT / 'trends' / 'bars_fits.csv')
    ratio = ratio[ratio.quantity == 'ratio']
    mm = pd.read_csv(OUT / 'trends' / 'mm_fits.csv').dropna(subset=['arm'])
    mm['ch'] = mm.channel.astype(int)
    ref = pd.read_csv(OUT / 'mm' / 'channel_reference.csv')
    ref['ch'] = 2 * ref.g + ref.end
    med = pd.read_csv(OUT / 'start_end' / 'medians.csv')
    spec = pd.read_csv(OUT / 'start_end' / 'spectra.csv')
    eff = pd.read_csv(OUT / 'start_end' / 'efficiency.csv')
    nf = pd.read_csv(OUT / 'trends' / 'noise_fits.csv')
    common = pd.read_csv(OUT / 'trends' / 'mm_common.csv').iloc[0]
    hour = pd.read_csv(OUT / 'trends' / 'mm_common_hour.csv')
    cser = pd.read_csv(OUT / 'trends' / 'mm_common_series.csv', parse_dates=['t'])
    noise, Q = noise_series()

    floor_end = float(np.median(noise['floor'][-10:]))
    floor_start = float(np.median(noise['floor'][:5]))

    chans = []
    for arm in ARMS:
        for ch in range(1, 9):
            g, e = (ch - 1) // 2, 2 - ch % 2
            key = f'{arm}{ch}'
            b = bars[(bars.arm == arm) & (bars.ch == ch)].iloc[0]
            m = mm[(mm.arm == arm) & (mm.ch == ch)].iloc[0]
            mdn = med[(med.arm == arm) & (med.g == g) & (med.end == e)].set_index('period')
            n = nf[(nf.arm == arm) & (nf.ch == ch)].iloc[0]
            q = Q[(Q.arm == arm) & (Q.ch == ch)].sort_values('t')
            rms_s, rms_e = q.noise_mV.iloc[:5].median(), q.noise_mV.iloc[-10:].median()
            exc_e = float(n.end2_mV2)
            proj = exc_e + max(float(n.slope2), 0.0) * CAMPAIGN_P
            status = ('drift' if key in DRIFT else 'threshold' if (arm, g) == ('D', 3)
                      else 'lowgain' if arm == 'A' else 'ok')
            chans.append(dict(
                id=key, wall=arm, ch=ch, group=g + 1, end=e, status=status, noisy_start=key in NOISY_START,
                mip=r(ref[(ref.arm == arm) & (ref.ch == ch)].a_mip_mV.iloc[0], 2),
                mip_start=r(mdn.loc['start', 'median'], 2), mip_end=r(mdn.loc['end', 'median'], 2),
                mip_start_err=r(mdn.loc['start', 'err'], 2), mip_end_err=r(mdn.loc['end', 'err'], 2),
                n_start=int(mdn.loc['start', 'size']), n_end=int(mdn.loc['end', 'size']),
                tf_change=r(b.change_pct, 2), tf_err=r(b.err_pct_day * b.span_days, 2),
                tf_days=r(b.span_days, 1), tf_runs=int(b.n_runs),
                mm_change=r(m.change_pct, 2), mm_err=r(m.err_pct_day * 14, 2),
                mm_rel=r(m.rel_change_pct, 2), mm_diurnal=r(m.diurnal_pct, 2),
                mm_threshold_limited=bool(m.threshold_limited),
                rms_start=r(rms_s, 3), rms_end=r(rms_e, 3),
                excess_start=r(n.start1_mV2, 3), excess_end=r(exc_e, 3),
                slope1=r(n.slope1, 4), slope1_err=r(n.slope1_err, 4),
                slope2=r(n.slope2, 4), slope2_err=r(n.slope2_err, 4),
                excess_proj=r(proj, 3), rms_proj=r(np.sqrt(floor_end ** 2 + proj), 3),
            ))
    C = pd.DataFrame(chans)

    walls = []
    for arm in ARMS:
        x = C[C.wall == arm]
        ok = x[~x.id.isin(DRIFT)]
        w = nf[(nf.arm == arm) & (nf.ch == 0)].iloc[0]
        gs = med[(med.arm == arm) & (med.end == 0)].set_index(['g', 'period'])['median']
        ef = eff[eff.arm == arm].sort_values('p')
        walls.append(dict(
            wall=arm, thr=WALL_THR[arm],
            mip=r(x.mip.median(), 2),
            group_sum_start=[r(gs.get((g, 'start')), 1) for g in range(4)],
            group_sum_end=[r(gs.get((g, 'end')), 1) for g in range(4)],
            tf_median=r(ok.tf_change.median(), 2), tf_min=r(ok.tf_change.min(), 2), tf_max=r(ok.tf_change.max(), 2),
            mm_median=r(ok[~ok.mm_threshold_limited].mm_change.median(), 2),
            excess_start=r(w.start1_mV2, 3), excess_end=r(w.end2_mV2, 3),
            slope1=r(w.slope1, 4), slope1_err=r(w.slope1_err, 4), slope2=r(w.slope2, 4), slope2_err=r(w.slope2_err, 4),
            head_start_1e18=[r(w.head_start1_1e18, 2), r(w.head_start2_1e18, 2)],
            zero_crossing_1e18=r(w.zero_crossing_1e18, 2),
            rms_start=r(ok.rms_start.median(), 3), rms_end=r(ok.rms_end.median(), 3),
            rms_proj=r(ok.rms_proj.median(), 3), rms_proj_max=r(ok.rms_proj.max(), 3),
            eff=[dict(frm=f, to=t, n=int(n), eff=r(e, 4), err=r(s, 4), eff_pass=r(p, 4))
                 for f, t, n, e, s, p in zip(ef['from'], ef.to, ef.n, ef.eff_both, ef.err, ef.eff_pass)],
            ratio=[dict(group=int(rr.g) + 1, change=r(rr.change_pct, 2),
                        err=r(rr.err_pct_day * rr.span_days, 2)) for rr in ratio[ratio.arm == arm].itertuples()],
        ))

    others = C[~C.id.isin(DRIFT)]
    tf_days, tf_series = daily_bars()
    mm_days, mm_series = daily_mm()
    c12 = cser.set_index('t').cm.resample('1D').median().dropna()
    bins = [c for c in spec.columns if c.startswith('b')]
    spectra = {}
    for s in spec.itertuples(index=False):
        d = s._asdict()
        spectra.setdefault(f'{s.arm}{2 * s.g + s.end}', {})[s.period] = [int(d[b]) for b in bins]

    J = dict(
        generated=pd.Timestamp.now().strftime('%Y-%m-%d'),
        source='nTof_x17/ntof_sipm_aging (export_site.py)',
        campaign_protons_1e18=CAMPAIGN_P,
        floor_start=r(floor_start, 3), floor_end=r(floor_end, 3),
        headline=dict(
            n_sipm=int(len(C)), others_median=r(others.tf_change.median(), 2),
            others_min=r(others.tf_change.min(), 2), others_max=r(others.tf_change.max(), 2),
            common_change=r(common.change_pct, 2), common_err=r(common.err_pct_day * 14, 2),
            diurnal=r(common.diurnal_pct, 2), diurnal_peak_h=r(common.diurnal_peak_h, 1),
            drift={k: r(C.set_index('id').tf_change[k], 1) for k in sorted(DRIFT)},
            slope2_range=[r(min(w['slope2'] for w in walls), 3), r(max(w['slope2'] for w in walls), 3)],
        ),
        channels=chans, walls=walls,
        tf=dict(days=tf_days, series=tf_series),
        mm=dict(days=mm_days, series=mm_series),
        common=dict(t=[t.strftime('%Y-%m-%dT%H:%M') for t in c12.index], pct=[r(100 * v, 3) for v in c12.values],
                    hour=[r(100 * v, 3) for v in hour['mean']], hour_err=[r(100 * v, 3) for v in hour['sem']]),
        noise=noise,
        spectra=dict(edges=[0.0 + 2.0 * i for i in range(len(bins) + 1)], data=spectra),
    )
    def walk(o, at='J'):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f'{at}.{k}')
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, f'{at}[{i}]')
        elif isinstance(o, float) and not np.isfinite(o):
            raise ValueError(f'non-finite value at {at}')
    walk(J)
    path = a.site / 'data' / 'x17-sipm.json'
    path.write_text(json.dumps(J, separators=(',', ':'), allow_nan=False), encoding='utf-8')
    print(f'wrote {path} ({path.stat().st_size / 1e3:.0f} kB)')
    print(C[['id', 'status', 'mip', 'mip_start', 'mip_end', 'tf_change', 'mm_change', 'excess_start',
             'excess_end', 'rms_start', 'rms_end', 'rms_proj']].to_string())
    for w in walls:
        print(w['wall'], w['rms_start'], w['rms_end'], w['rms_proj'], w['rms_proj_max'], w['group_sum_start'],
              w['group_sum_end'], [e['eff'] for e in w['eff']])
    return 0


if __name__ == '__main__':
    sys.exit(main())
