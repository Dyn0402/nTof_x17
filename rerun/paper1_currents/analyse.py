#!/usr/bin/env python3
"""analyse.py [--res DIR] [--fig DIR] [--bulk DIR] -- numbers and figures from per_run_currents.csv (made by extract.py).
Other inputs, all in the repo: rerun/paper1_ops/results/tradeoff.csv (discharge rate, efficiency and track charge per bench
row), rerun/paper1_gas/figures/gas_drying.csv (water in C and D on 26 June). Writes <res>/summary.json, <res>/i490_by_night.csv,
<res>/fits.csv, <res>/drift_in_time.csv, <res>/covariates.csv and <fig>/*.{png,pdf,csv}."""
import argparse, json, os, sys
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'papers'))
import paper_style as ps  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
DET = dict(A='det3', B='det2', C='det6', D='det7', E='det4'); CH = list('ABCDE')
CFGNAME = {'mx17_det1_det2_overnight_6-17-26': {'A': 'mx17_2', 'B': 'mx17_1'}}        # renumbered later
NIGHT = {'mx17_det1_det2_overnight_6-17-26': '17 June', 'mx17_det1_det2_short_6-18-26': '18 June',
         'mx17_det2_det3_weekend_6-19-26': '19 June', 'mx17_det2_det3_weekend_6-20-26': '20-22 June',
         'mx17_det3_test_6-22-26': '22 June, day', 'mx17_det2_det3_overnight_6-22-26': '22 June', 'mx17_det3_det4_overnight_6-23-26': '23 June',
         'mx17_det4_day_6-24-26': '24 June', 'mx17_det3_day_6-25-26': '25 June', 'mx17_det3_long_run_6-25-26': '25 June, 1 min',
         'mx17_det3_quick_6-26-26': '26 June, 530 V', 'mx17_det6_det7_overnight_6-26-26': '26 June, night', 'mx17_det6_det7_hv_scan_6-26-26': '26 June, day',
         'mx17_det3_saturday_scan_6-27-26': '27 June', 'mx17_det3_p2_det1_overnight_6-27-26': '28 June'}
PLATEAU_HV = dict(A=470, B=480, C=480, D=430)       # best efficiency of each scan, rerun/paper1_ops/README.md verdict 1
LONG = dict(A=[('mx17_det3_saturday_scan_6-27-26', 'long_run_resist_490V_drift_1000V'), ('mx17_det3_p2_det1_overnight_6-27-26', 'long_run_p2_det1_sanity_check')],
            B=[('mx17_det2_det3_overnight_6-22-26', 'long_run')], C=[('mx17_det6_det7_overnight_6-26-26', 'long_run')],
            D=[('mx17_det6_det7_overnight_6-26-26', 'long_run')], E=[('mx17_det4_day_6-24-26', 'long_run')])


def scan_of(R, c, run):
    g = R[(R.chamber == c) & (R.run == run) & ~R.flag.fillna('').str.contains('cathode|no load') & R.subrun.str.contains('resist_') &
          ~R.subrun.str.startswith(('drift_scan', 'long_run'))]
    return g.sort_values('V_set')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--res', default=os.path.join(HERE, 'results')); ap.add_argument('--fig', default=os.path.join(HERE, 'figures'))
    ap.add_argument('--bulk', default=os.path.join(os.environ.get('WORK_DATA', '/tmp'), 'claude-jobs/08e670c7/currents'))
    a = ap.parse_args(); os.makedirs(a.fig, exist_ok=True)
    R = pd.read_csv(os.path.join(a.res, 'per_run_currents.csv')); R['flag'] = R.flag.fillna(''); R['night'] = R.run.map(NIGHT)
    R['t'] = pd.to_datetime(R.t_start); ok = R[~R.flag.str.contains('no load')]; S = {}
    # ---------------- voltage dependence, per chamber and night
    fits, scans = [], {}
    for c in CH:
        for run in ok[ok.chamber == c].sort_values('t').run.unique():
            g = scan_of(ok, c, run)
            if len(g) < 6 or run == 'mx17_det2_det3_weekend_6-19-26' and c == 'A':
                continue
            scans[c, run] = g; V, I = g.V_read.to_numpy(), g.I_uA.to_numpy(); r = dict(chamber=c, run=run, night=NIGHT[run], n=len(g), V_lo=V.min(), V_hi=V.max(), I_lowest_V=I[0])
            # floor proportional to V (a leak through a resistance) + exponential, fitted to ln I so that every point counts alike
            f = lambda V, lf, la, d: np.log(np.exp(lf) * V / 490 + np.exp(la) * 2 ** ((V - 490) / d))
            try:
                p, cov = curve_fit(f, V, np.log(I), p0=(np.log(I.min()), np.log(max(np.interp(490, V, I) - I.min(), .05)), 13), bounds=([-9, -9, 3], [3, 3, 80]))
                e = np.sqrt(np.diag(cov)); r.update(leak490=np.exp(p[0]), leak490_err=np.exp(p[0]) * e[0], A490=np.exp(p[1]), A490_err=np.exp(p[1]) * e[1], dbl=p[2], dbl_err=e[2],
                                                 rms_ln=float(np.sqrt(np.mean((np.log(I) - f(V, *p)) ** 2))))
            except Exception as x:
                print('fit', c, run, x)
            for lo, hi in ((485, 500), (500, 520)):          # doubling voltage of the measured current itself, no model
                m = (g.V_set >= lo) & (g.V_set <= hi)
                if m.sum() >= 2:
                    r[f'dbl_{lo}_{hi}'] = np.log(2) / np.polyfit(V[m], np.log(I[m]), 1)[0]
            fits.append(r)
    F = pd.DataFrame(fits); F.round(4).to_csv(os.path.join(a.res, 'fits.csv'), index=False)
    # the fit quoted in the technical report: I = b + A 2^((V-490)/d), plain least squares, 27 June
    g = scans['A', 'mx17_det3_saturday_scan_6-27-26']; lin = lambda V, b, A, d: b + A * 2 ** ((V - 490) / d)
    p, cov = curve_fit(lin, g.V_read, g.I_uA, p0=(.17, 1, 12)); e = np.sqrt(np.diag(cov))
    S['T3_fit_reproduced'] = dict(b=[p[0], e[0]], A490=[p[1], e[1]], doubling_V=[p[2], e[2]], n=len(g))
    S['T3_fit_two_halves'] = {}
    for k in ('hv_scan_', 'hv_scan2'):
        h = g[g.subrun.str.startswith(k)]; q, cq = curve_fit(lin, h.V_read, h.I_uA, p0=(.17, 1, 12)); S['T3_fit_two_halves'][k] = [float(q[1]), float(q[2])]
    # ---------------- current at 490 V per chamber and night
    fac = {}                                               # I(490)/I(V) from the chamber's own scans, for nights without a 490 V point
    for (c, run), g in scans.items():
        L = lambda v: np.exp(np.interp(v, g.V_set.groupby(g.V_set).mean(), np.log(g.I_uA).groupby(g.V_set).mean()))
        for v in (495, 500):
            if g.V_set.min() <= 490 and g.V_set.max() >= v and not (c == 'E'):
                fac.setdefault((c, v), []).append(float(L(490) / L(v)))
    rows = []
    for (c, run), g in ok[~ok.flag.str.contains('cathode')].groupby(['chamber', 'run']):
        d = g[(g.V_set == 490)]
        for _, x in d.iterrows():
            rows.append(dict(chamber=c, run=run, subrun=x.subrun, night=NIGHT[run], t=x.t, V=490, I490=x.I_uA, lo=x.I_uA, hi=x.I_uA, how='measured', hours=x.hours, short=x.hours < 5 / 60, V_drift=x.V_drift))
        for _, x in g[g.V_set.isin([495, 500]) & ~g.subrun.str.contains('resist_')].iterrows():
            fs = fac.get((c, x.V_set), [1.0])              # E: no gain rise seen, factor 1
            rows.append(dict(chamber=c, run=run, subrun=x.subrun, night=NIGHT[run], t=x.t, V=x.V_set, I490=x.I_uA * np.mean(fs), lo=x.I_uA * min(fs), hi=x.I_uA * max(fs), how=f'scaled from {x.V_set:.0f} V', hours=x.hours, short=x.hours < 5 / 60, V_drift=x.V_drift))
    N = pd.DataFrame(rows).sort_values(['chamber', 't']); N.round(4).to_csv(os.path.join(a.res, 'i490_by_night.csv'), index=False)
    S['scale_factors_490'] = {f'{c} {v:.0f}V': np.round(x, 3).tolist() for (c, v), x in fac.items()}
    S['chambers'] = {}
    for c in CH:
        m = N[(N.chamber == c)]; d = m[(m.how == 'measured')]; dn = d.groupby('run').I490.median(); al = m.groupby('run').I490.median()
        t = dict(measured_490=[float(d.I490.min()), float(d.I490.median()), float(d.I490.max())], n_nights_measured=int(len(dn)),
                 nights_measured={NIGHT[k]: round(float(v), 3) for k, v in dn.items()}, with_scaled=[float(m.I490.min()), float(np.median(al)), float(m.I490.max())], n_nights_all=int(len(al)))
        t['long_run'] = []
        for run, sub in LONG[c]:
            x = ok[(ok.chamber == c) & (ok.run == run) & (ok.subrun == sub)].iloc[0]
            t['long_run'].append(dict(night=NIGHT[run], V=x.V_set, I=x.I_uA, p16=x.I_p16, p84=x.I_p84, first=x.I_first, last=x.I_last, hours=x.hours))
        if c in PLATEAU_HV:
            v = PLATEAU_HV[c]; x = ok[(ok.chamber == c) & (ok.V_set == v) & ~ok.flag.str.contains('cathode')]
            t['best_HV'] = dict(V=v, I_by_night={NIGHT[k]: round(float(u), 3) for k, u in x.groupby('run').I_uA.median().items()})
        op = ok[(ok.chamber == c) & ok.V_set.between(490, 500) & ~ok.flag.str.contains('cathode')]
        t['range_490_500V'] = [float(op.I_uA.min()), float(op.I_uA.max())]; S['chambers'][c] = t
    # ---------------- change with time at fixed voltage (sub-runs over 45 min)
    D = ok[(ok.hours > 0.75) & ~ok.flag.str.contains('cathode')][['chamber', 'night', 'run', 'subrun', 't_start', 'hours', 'V_set', 'I_first', 'I_last', 'I_min', 'I_max', 'slope_pct_per_h']].copy()
    D['last_over_first'] = D.I_last / D.I_first; D.round(4).to_csv(os.path.join(a.res, 'drift_in_time.csv'), index=False)
    S['long_runs'] = dict(n=len(D), falls_over_5pct=int((D.last_over_first < .95).sum()), rises_over_5pct=int((D.last_over_first > 1.05).sum()), within_5pct=int(D.last_over_first.between(.95, 1.05).sum()),
                          ratio_range=[float(D.last_over_first.min()), float(D.last_over_first.max())])
    # ---------------- covariates: discharge rate, efficiency, track charge
    T = pd.read_csv(os.path.join(REPO, 'rerun/paper1_ops/results/tradeoff.csv'))
    inv = {'mx17_3': 'A', 'mx17_2': 'B', 'mx17_6': 'C', 'mx17_7': 'D', 'mx17_4': 'E'}
    T['chamber'] = [('A' if d == 'mx17_2' else 'B') if r == 'mx17_det1_det2_overnight_6-17-26' else inv[d] for r, d in zip(T.run, T.det)]
    M = ok[~ok.flag.str.contains('cathode')].merge(T[['chamber', 'run', 'subrun', 'eff_ig', 'n_ig', 'cens_25', 'f_sat', 'spark_per_trig', 'epoch_rate_hz']], on=['chamber', 'run', 'subrun'])
    M.round(5).to_csv(os.path.join(a.res, 'covariates.csv'), index=False)
    X = M[(M.chamber == 'A') & M.V_set.between(490, 500) & ~M.subrun.str.startswith('drift_scan')].copy()
    k = {490: 1.0, 495: np.mean(fac['A', 495]), 500: np.mean(fac['A', 500])}
    X['I490'] = X.I_uA * X.V_set.map(k); X['dis490'] = X.epoch_rate_hz * 10 ** ((490 - X.V_set) / 27)        # discharges x10 per 27 V (paper1_ops)
    X['q490'] = np.where(X.f_sat < .7, X.cens_25 * 2 ** ((490 - X.V_set) / 16.7), np.nan)
    def sp(x, y):
        m = np.isfinite(x) & np.isfinite(y); r = spearmanr(x[m], y[m]); return dict(rho=float(r[0]), p=float(r[1]), n=int(m.sum()))
    # sub-runs of one night are not independent, so the correlation is also given on night medians
    XN = X.groupby('run')[['I490', 'dis490', 'q490', 'eff_ig']].median()
    S['A_at_490_500V'] = dict(vs_discharge_rate=sp(X.I490, X.dis490), vs_track_charge=sp(X.I490, X.q490), vs_discharge_rate_nights=sp(XN.I490, XN.dis490), vs_track_charge_nights=sp(XN.I490, XN.q490),
                              nights=json.loads(XN.round(4).rename(index=NIGHT).to_json(orient='index')))
    dead = M[(M.eff_ig < 5) & (M.V_set >= 490)]; S['current_without_tracks'] = [dict(chamber=x.chamber, night=x.night, subrun=x.subrun, V=x.V_set, I=x.I_uA, eff=x.eff_ig, spark_per_trig=x.spark_per_trig, n_tracks=int(x.n_ig)) for x in dead.itertuples()]
    # ---------------- exponent current ~ charge^n over 470-495 V, with and without the leak
    S['exponent_470_495'] = {}
    for (c, run), g in scans.items():
        m = M[(M.chamber == c) & (M.run == run) & (M.V_set.between(470, 495)) & (M.f_sat < .6) & M.cens_25.notna() & M.subrun.isin(g.subrun)]
        if len(m) >= 4:
            low = g[g.V_set == g.V_set.min()].iloc[0]; leak = low.I_uA * m.V_set / low.V_set; z = np.log(m.cens_25)
            e1 = np.polyfit(z, np.log(m.I_uA), 1)[0]; net = (m.I_uA - leak); e2 = np.polyfit(z[net > 0], np.log(net[net > 0]), 1)[0] if (net > 0).sum() > 3 else np.nan
            S['exponent_470_495'][f'{c} {NIGHT[run]}'] = dict(raw=float(e1), leak_subtracted=float(e2), n=len(m), current_ratio=float(m.sort_values('V_set').I_uA.iloc[-1] / m.sort_values('V_set').I_uA.iloc[0]))
    # ---------------- E: the scan is a decay in time, not a voltage dependence
    E = ok[(ok.chamber == 'E')].sort_values('t'); s465 = E[E.V_set == 465].iloc[0]; after = E[(E.run == s465.run) & (E.subrun == 'long_run')].iloc[0]; before = E[E.subrun == 'longer_run'].iloc[0]; s525 = E[E.V_set == 525].iloc[0]
    S['E_steps'] = dict(end_495V_before_scan=before.I_last, start_525V=s525.I_first, end_465V=s465.I_last, start_495V_after_scan=after.I_first)
    # ---------------- drift voltage (27 June, 490 V)
    d = ok[(ok.chamber == 'A') & ok.subrun.str.startswith('drift_scan')].sort_values('V_drift'); S['drift_scan_490V'] = {f'{v:.0f}': float(i) for v, i in zip(d.V_drift, d.I_uA)}
    # ---------------- cathode: ions
    ions = {}
    for c, run in (('A', 'mx17_det3_saturday_scan_6-27-26'), ('A', 'mx17_det2_det3_overnight_6-22-26'), ('B', 'mx17_det2_det3_overnight_6-22-26'), ('B', 'mx17_det2_det3_weekend_6-20-26'), ('B', 'mx17_det1_det2_overnight_6-17-26')):
        g = scans[c, run]; s, cv = np.polyfit(g.I_uA, 1000 * g.I_drift_uA, 1, cov=True); ions[f'{c} {NIGHT[run]}'] = [float(s[0]), float(np.sqrt(cv[0, 0]))]
    S['cathode_nA_per_uA'] = ions
    # ---------------- water on 26 June
    B = pd.read_csv(os.path.join(a.bulk, 'binned_5min.csv'), parse_dates=['t']); B['flag'] = B.flag.fillna('')
    W = pd.read_csv(os.path.join(REPO, 'rerun/paper1_gas/figures/gas_drying.csv')); W = W[W.panel == 'a/b'].sort_values('hours_626'); S['water_26June_495V'] = {}; wat = {}
    for c in 'CD':
        b = B[(B.chamber == c) & B.run.str.contains('6-26') & (B.V.between(494, 497))].copy(); b['h'] = (b.t - pd.Timestamp('2026-06-26')).dt.total_seconds() / 3600
        b = b.groupby((b.h * 2).astype(int)).agg(h=('h', 'mean'), I=('I', 'median')); w = W[W.det == DET[c]]; b['w'] = np.interp(b.h, w.hours_626, w.water, left=np.nan, right=np.nan); b = b.dropna(); wat[c] = b
        S['water_26June_495V'][c] = dict(rho=float(spearmanr(b.w, b.I)[0]), n=len(b), water=[float(b.w.iloc[0]), float(b.w.iloc[-1])], I=[float(b.I.iloc[0]), float(b.I.iloc[-1])])
    json.dump(S, open(os.path.join(a.res, 'summary.json'), 'w'), indent=1, default=float)

    # ================ figures
    ps.use(); mk = ['o', 's', '^', 'D', 'v', 'P', 'X']
    fig, ax = plt.subplots(2, 3, figsize=(7.6, 5.0), sharex=True, sharey=True); ax = ax.ravel(); out = []
    for x, c in zip(ax, CH):
        k = 0
        for (cc, run), g in scans.items():
            if cc != c: continue
            x.plot(g.V_read, g.I_uA, marker=mk[k], ms=3.2, lw=.8, color=ps.color(DET[c]), alpha=1 - .2 * k if k < 4 else .3, mfc='white' if k % 2 else None, label=NIGHT[run]); k += 1; out.append(g.assign(chamber=c))
        o = ok[(ok.chamber == c) & ~ok.subrun.str.contains('resist_') & ~ok.flag.str.contains('short|cathode')]
        o = pd.concat([o, ok[(ok.chamber == c) & ok.run.str.contains('quick')]]); x.plot(o.V_read, o.I_uA, ls='none', marker='_', ms=9, mew=1.3, color=ps.ACCENT, label='fixed-voltage runs')
        x.set_yscale('log'); x.set_title(f'chamber {c}', fontsize=9); x.legend(fontsize=6.3, loc='upper left') if c != 'B' else x.legend(fontsize=6.3, loc='lower left', bbox_to_anchor=(0, .12)); x.axvline(490, color=ps.MUTED, lw=.6, ls=':')
    ax[5].axis('off'); [x.set_xlabel('resistive-strip voltage [V]') for x in ax[2:5]]; [x.set_ylabel(r'current [$\mu$A]') for x in (ax[0], ax[3])]; ax[2].tick_params(labelbottom=True)
    fig.tight_layout(); ps.save(fig, os.path.join(a.fig, 'current_vs_voltage'), data=pd.concat(out)[['chamber', 'night', 'V_read', 'I_uA', 't_start']]); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.5)); o = []
    for c in CH:
        b = B[(B.chamber == c) & (B.V.between(489, 502)) & ~B.flag.str.contains('no load|cathode')].copy(); b['V5'] = (b.V / 5).round() * 5
        b['I490'] = [i * (np.mean(fac.get((c, v), [1.0])) if v > 490 else 1) for i, v in zip(b.I, b.V5)]; o.append(b); first = True
        for run, g in b.groupby('run'):
            ax.plot(g.t, g.I490, ls='none', marker='.', ms=2.6, color=ps.color(DET[c]), label=f'chamber {c}' if first else None); first = False
    ax.set_yscale('log'); ax.set_ylabel(r'current scaled to 490 V [$\mu$A]'); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d')); ax.xaxis.set_major_locator(mdates.DayLocator()); ax.set_xlabel('day of June 2026')
    ax.legend(ncol=5, loc='lower center', bbox_to_anchor=(.5, 1.0), markerscale=3); fig.tight_layout(); ps.save(fig, os.path.join(a.fig, 'current_vs_time'), data=pd.concat(o)[['chamber', 'run', 't', 'V', 'I', 'I490']]); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.8)); nn = [n for n in NIGHT.values() if n in set(X.night)]
    for k, n in enumerate(nn):
        g = X[X.night == n]; ax[0].plot(g.dis490.clip(lower=1e-3), g.I490, ls='none', marker=(mk + ['*'])[k], ms=4.5, color=ps.color('det3'), mfc='white' if k % 2 else None, label=n); ax[1].plot(g.q490, g.I490, ls='none', marker=(mk + ['*'])[k], ms=4.5, color=ps.color('det3'), mfc='white' if k % 2 else None)
    for x in ax[:2]: x.set_xscale('log'); x.set_yscale('log'); x.set_ylim(.1, 3)
    ax[0].set_xlabel('discharges per second'); ax[1].set_xlabel('track charge (25th pct.) [ADC]'); ax[0].set_ylabel(r'chamber A, scaled to 490 V [$\mu$A]'); ax[0].legend(fontsize=6)
    for c in 'CD': ax[2].plot(wat[c].w, wat[c].I / wat[c].I.iloc[-1], marker='o', ms=3, lw=.7, color=ps.color(DET[c]), label=f'chamber {c}')
    ax[2].set_xlabel('water in the gas [%]'); ax[2].set_ylabel('current at 495 V / last value'); ax[2].legend(fontsize=7); fig.tight_layout(); ps.save(fig, os.path.join(a.fig, 'covariates'), data=X); plt.close(fig)
    print(json.dumps(S, indent=1, default=float)); print(F.round(3).to_string()); print(N.round(3).drop(columns=['run']).to_string()); print(D.drop(columns=['run']).round(3).to_string())


if __name__ == '__main__':
    main()
