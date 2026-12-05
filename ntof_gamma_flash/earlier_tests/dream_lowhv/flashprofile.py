"""profile.py -- question (1): the flash charge across the chamber, vertical (FEU 4, s4 up) and horizontal
(FEU 5, s5), for each February configuration, and the ratios between configurations.

Per configuration (configs.py) the charge per channel is taken at the highest resist voltage V_hi where
DREAM does not rail (fraction of dedicated-pulse channel-events at the upper rail < RAIL_MAX in both
views), as the difference of the dedicated-pulse mean area between V_hi and V_lo ~ V_hi - 40 V. The
difference removes the per-channel pickup exactly if the pickup does not depend on the resist voltage;
the pickup-subtracted single-voltage value (V_hi minus the run's 0 V / 0 V sub-run) is kept as a check.
Window: 0.4-3 us (w3) for the 6 and 11 mm gaps and 0.4-6 us (w6) for 30 mm; the prompt part
0.4-1.5 us (w1) is kept too.

Live channels: pedestal-run sigma within 0.6-3x the FEU median, and a response above 25 % of the FEU
median in that configuration. Profiles are binned in 25 mm (32 strips) and normalised to their mean.
A ratio between two configurations is taken channel by channel (channels live in both), so the strip
structure common to both (gain, coupling) cancels; its tilt is a straight-line fit
r(s) = r0 (1 + k (s - 200 mm) / 100 mm) to the binned median ratio, with errors scaled by sqrt(chi2/ndf).

    ../../../.venv/bin/python flashprofile.py
Outputs: results/profile_<key>.csv, results/profile_summary.csv, results/profile_ratios.csv,
         out/profile_raw.png, out/profile_ratios_*.png
"""
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lh_io as io  # noqa: E402
import reduce as rd  # noqa: E402
import scan  # noqa: E402
from configs import CONF, sub as subname  # noqa: E402

RAIL_MAX = 0.02
DV = 40
BIN = 25.0
NB = 16
FC = scan.ADC_AREA_PER_FC


def volts(run, drift):
    out = []
    for f in glob.glob(os.path.join(io.cache_dir(), f'feb_{run}_resist_*V_drift_{drift}V_feu4.npz')):
        m = re.search(r'resist_(\d+)V_drift', f)
        V = int(m.group(1))
        if V > 0 and os.path.exists(f.replace('_feu4', '_feu5')):
            out.append(V)
    return sorted(out)


def ded_mean(run, sub, feu, key):
    d = rd.load('feb', run, sub, feu)
    c = scan.classes(d['e10']) == 'ded'
    return d[key][c].mean(0) / FC, d['rail_hi'][c].mean(0), int(c.sum()), d[key][c] / FC


def rail_frac(run, sub, feu, live):
    d = rd.load('feb', run, sub, feu)
    c = scan.classes(d['e10']) == 'ded'
    return float(d['rail_hi'][c][:, live].mean())


def choose(cfg):
    run, dr = cfg['run'], cfg['drift_V']
    Vs = volts(run, dr)
    live = {f: scan.live_mask('feb', run, subname(Vs[0], dr), f) for f in (4, 5)}
    ok = [V for V in Vs if max(rail_frac(run, subname(V, dr), f, live[f]) for f in (4, 5)) < RAIL_MAX]
    if not ok:
        return None
    Vh = max(ok)
    lows = [V for V in Vs if V <= Vh - 20]
    if not lows:
        return None
    Vl = min(lows, key=lambda V: abs(V - (Vh - DV)))
    return Vh, Vl, live


def config_profile(key, cfg, Vh=None, Vl=None):
    ch = choose(cfg)
    if ch is None:
        return None
    vh, vl, live = ch
    Vh = Vh or vh
    Vl = Vl or vl
    run, dr = cfg['run'], cfg['drift_V']
    win = 'area_w6' if cfg['gap_mm'] >= 30 else 'area_w3'
    pos = io.strip_positions('feb', run)
    out = dict(key=key, Vh=Vh, Vl=Vl, win=win)
    rows = []
    for feu in (4, 5):
        qh, rh, nh, _ = ded_mean(run, subname(Vh, dr), feu, win)
        ql, rl, nl, _ = ded_mean(run, subname(Vl, dr), feu, win)
        q1h = ded_mean(run, subname(Vh, dr), feu, 'area_w1')[0]
        q1l = ded_mean(run, subname(Vl, dr), feu, 'area_w1')[0]
        q = qh - ql
        if cfg['pickup'] is not None and os.path.exists(rd.cache_path('feb', *cfg['pickup'], feu)):
            qp = qh - ded_mean(*cfg['pickup'], feu, win)[0]
        else:
            qp = np.full(io.NC, np.nan)
        lv = live[feu] & (q > 0.25 * np.median(q[live[feu]]))
        s = pos[feu][2]
        for c in range(io.NC):
            rows.append(dict(feu=feu, channel=c, s_mm=s[c], live=bool(lv[c]), q_diff_fC=q[c], q_hi_fC=qh[c],
                             q_pickupsub_fC=qp[c], q_prompt_diff_fC=q1h[c] - q1l[c], rail_hi=rh[c]))
        out[f'mean_q_diff_{feu}'] = float(q[lv].mean())
        out[f'mean_q_hi_{feu}'] = float(qh[lv].mean())
        out[f'mean_q_pickupsub_{feu}'] = float(np.nanmean(qp[lv]))
        out[f'n_live_{feu}'] = int(lv.sum())
        out[f'n_ded_{feu}'] = nh
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(io.results_dir(), f'profile_{key}.csv'), index=False, float_format='%.4g')
    return out, df


def binned(df, feu, col, norm=True):
    d = df[(df.feu == feu) & df.live]
    b = np.floor(d.s_mm / BIN).astype(int).clip(0, NB - 1)
    m = np.array([d[col][b == k].mean() if (b == k).sum() >= 8 else np.nan for k in range(NB)])
    e = np.array([d[col][b == k].std() / np.sqrt((b == k).sum()) if (b == k).sum() >= 8 else np.nan
                  for k in range(NB)])
    if norm:
        mm = np.nanmean(m)
        m, e = m / mm, e / mm
    return (np.arange(NB) + 0.5) * BIN, m, e


def tilt(x, r, e):
    ok = np.isfinite(r) & np.isfinite(e) & (e > 0)
    if ok.sum() < 4:
        return np.nan, np.nan, np.nan
    u = (x[ok] - 200.0) / 100.0
    A = np.vstack([np.ones(ok.sum()), u]).T
    W = 1 / e[ok] ** 2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    p = cov @ (A.T @ (W * r[ok]))
    chi = float(np.sum(W * (r[ok] - A @ p) ** 2) / max(ok.sum() - 2, 1))
    k = p[1] / p[0]
    ek = np.sqrt(cov[1, 1] * max(chi, 1)) / p[0]
    return float(k), float(ek), chi


def ratio(dfa, dfb, feu, col='q_diff_fC'):
    a = dfa[dfa.feu == feu].set_index('channel')
    b = dfb[dfb.feu == feu].set_index('channel')
    ok = a.live & b.live
    r = (a[col] / b[col])[ok]
    s = a.s_mm[ok]
    r = r / r.median()
    bb = np.floor(s / BIN).astype(int).clip(0, NB - 1)
    med = np.array([np.median(r[bb == k]) if (bb == k).sum() >= 8 else np.nan for k in range(NB)])
    err = np.array([1.2533 * r[bb == k].std() / np.sqrt((bb == k).sum()) if (bb == k).sum() >= 8 else np.nan
                    for k in range(NB)])
    return (np.arange(NB) + 0.5) * BIN, med, err


RATIOS = [
    # (label, numerator, denominator, what it tests)
    ('20cm/55cm B4C', 'cf6_b4c_20', 'cf6_b4c_55', 'distance'),
    ('20cm/55cm lead', 'cf6_lead_20', 'cf6_lead_55', 'distance'),
    ('control B4C 55cm run_130/run_128', 'cf6_b4c_55b', 'cf6_b4c_55', 'repeatability (2.5 h)'),
    ('lead/B4C at 55cm', 'cf6_lead_55', 'cf6_b4c_55', 'target (55 cm)'),
    ('lead/B4C at 20cm', 'cf6_lead_20', 'cf6_b4c_20', 'target (20 cm)'),
    ('empty/B4C at 20cm', 'cf6_empty_20', 'cf6_b4c_20', 'target'),
    ('carbon/empty at 20cm', 'cf6_carbon_20', 'cf6_empty_20', 'target (capsule vs none)'),
    ('11mm/6mm carbon 20cm', 'cf11_carbon_20', 'cf6_carbon_20', 'gap (11 vs 6 mm; detector reopened)'),
    ('30mm/6mm(Al) carbon', 'al30_carbon_20', 'al6_carbon_20', 'gap (30 vs 6 mm, Al frame)'),
    ('carbon/none 30mm', 'al30_carbon_20', 'al30_none_20', 'target (30 mm)'),
    ('lead/none 30mm', 'al30_lead_20', 'al30_none_20', 'target (30 mm)'),
    ('B4C/none 30mm', 'al30_b4c_20', 'al30_none_20', 'target (30 mm)'),
    ('carbon frame/Al frame 6mm carbon', 'cf6_carbon_20', 'al6_carbon_20', 'frame (+ remounting, 8 days)'),
    ('carbon frame/Al frame 6mm lead', 'cf6_lead_20', 'al6_lead_20', 'frame'),
]


def main():
    summ, dfs = [], {}
    for key, cfg in CONF.items():
        try:
            r = config_profile(key, cfg)
        except Exception as e:  # noqa: BLE001
            print('skip', key, e)
            continue
        if r is None:
            print('skip', key, 'no unrailed pair')
            continue
        o, df = r
        dfs[key] = df
        for feu in (4, 5):
            x, m, e = binned(df, feu, 'q_diff_fC')
            k, ek, chi = tilt(x, m, e)
            xp, mp, ep = binned(df, feu, 'q_pickupsub_fC')
            kp, ekp, _ = tilt(xp, mp, ep)
            o[f'tilt_{feu}'] = k
            o[f'tilt_err_{feu}'] = ek
            o[f'tilt_pickupsub_{feu}'] = kp
            inner = (x > 25) & (x < 375)
            o[f'rms_{feu}'] = float(np.nanstd(m[inner]) / np.nanmean(m[inner]))
            o[f'max_over_mean_{feu}'] = float(np.nanmax(m[inner]))
            o[f'min_over_mean_{feu}'] = float(np.nanmin(m[inner]))
        o.update({k: v for k, v in cfg.items() if k not in ('pickup',)})
        summ.append(o)
        print(key, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k != 'note'})
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(io.results_dir(), 'profile_summary.csv'), index=False, float_format='%.4g')

    # raw profiles
    fig, axs = plt.subplots(2, 1, figsize=(13, 10))
    for key, df in dfs.items():
        for j, feu in enumerate((4, 5)):
            x, m, e = binned(df, feu, 'q_diff_fC')
            axs[j].errorbar(x, m, e, marker='o', ms=3, lw=1, capsize=0, label=key)
    axs[0].set_xlabel('s4 [mm] (vertical, + = up = beam direction)')
    axs[1].set_xlabel('s5 [mm] (horizontal)')
    for a in axs:
        a.set_ylabel('flash charge per strip / mean (25 mm bins)')
        a.grid(alpha=.3)
        a.legend(fontsize=6, ncol=3)
    axs[0].set_title('Flash charge profile, difference of two non-railing voltages, dedicated pulses')
    plt.tight_layout()
    plt.savefig(os.path.join(io.out_root(), 'profile_raw.png'), dpi=85)
    plt.close()

    rows = []
    groups = {}
    for lab, a, b, what in RATIOS:
        if a not in dfs or b not in dfs:
            print('ratio skipped', lab)
            continue
        r = dict(ratio=lab, num=a, den=b, tests=what)
        for feu in (4, 5):
            x, med, err = ratio(dfs[a], dfs[b], feu)
            k, ek, chi = tilt(x, med, err)
            r[f'tilt_{feu}'] = k
            r[f'tilt_err_{feu}'] = ek
            r[f'chi2ndf_{feu}'] = chi
            inner = (x > 25) & (x < 375)
            r[f'rms_{feu}'] = float(np.nanstd(med[inner]))
            groups.setdefault(what.split(' ')[0], []).append((lab, feu, x, med, err, k, ek))
        ma = S.set_index('key')
        r['mean_ratio_q_hi_4'] = float(ma.loc[a, 'mean_q_hi_4'] / ma.loc[b, 'mean_q_hi_4']) \
            if ma.loc[a, 'Vh'] == ma.loc[b, 'Vh'] else np.nan
        r['Vh_num'] = int(ma.loc[a, 'Vh'])
        r['Vh_den'] = int(ma.loc[b, 'Vh'])
        rows.append(r)
        print(lab, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(io.results_dir(), 'profile_ratios.csv'), index=False, float_format='%.4g')
    for g, items in groups.items():
        fig, axs = plt.subplots(1, 2, figsize=(14, 5))
        for lab, feu, x, med, err, k, ek in items:
            axs[0 if feu == 4 else 1].errorbar(x, med, err, marker='o', ms=3, lw=1,
                                                label=f'{lab}: tilt {100 * k:+.1f} +- {100 * ek:.1f} %/100 mm')
        axs[0].set_xlabel('s4 [mm] (vertical, + = up)')
        axs[1].set_xlabel('s5 [mm] (horizontal)')
        for a in axs:
            a.axhline(1, color='k', lw=0.5)
            a.set_ylabel('ratio per strip / median (25 mm bins, median)')
            a.grid(alpha=.3)
            a.legend(fontsize=7)
            a.set_ylim(0.6, 1.4)
        fig.suptitle(f'Profile ratios: {g}')
        plt.tight_layout()
        plt.savefig(os.path.join(io.out_root(), f'profile_ratios_{g}.png'), dpi=85)
        plt.close()


if __name__ == '__main__':
    main()
