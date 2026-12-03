"""gain_curve.py -- deliverables 2 and 3: flash charge per channel vs resist voltage (run_6).

For every FEU (chamber, view), sub-run and beam class (dedicated / parasitic) it averages the
integrated waveform (area, ADC x 20-ns sample over 0.24-3.0 us, pedestal from the day's pedestal
run) over the good channels and the flash events of that class.

The low-voltage sub-runs carry an electromagnetic pickup that is as large as the charge signal
there. The pickup level P is taken as the mean over the sub-runs resistdrop270-300 (A: 265-235 V),
where the area no longer changes with voltage; its scatter over those sub-runs, and the jump at
resistdrop310, give the systematic. Net charge N(V) = S(V) - P.

Fits (chamber A, both views, both classes; D shown but pickup-limited):
  1. ln N = a + V / V_e on the clean range (railed fraction < 2 %, N > 5 sigma_P): the e-folding
     voltage of the gain.
  2. A Townsend model with the alpha(E) shape of the Garfield++ simulation of this gas
     (garfield_sim/results/Ar_CF4_iC4H10_88_10_2_CERN_450m.json, 150 um gap, no Penning), scaled
     by a free factor k (Penning transfer, gap): G(V) = exp(k * d * alpha(V/d)), with
     alpha/p = A exp(-B p / E) fitted to the simulation. N(V) = Q1 * (G(V) - G(V_P)). Q1 is the
     charge per channel at gain 1 that this MODEL implies; it is an extrapolation, not a plateau.

Conversion: Q[fC] = area / (ADC_per_fC * A_imp / 20 ns) with A_imp = 306 ns the area of the
unit-peak DREAM impulse response (results/dream_response.json); 600 fC range -> 6.83 ADC/fC ->
104.5 ADC*sample per fC; 200 fC range -> 313.5.

    ../../.venv/bin/python gain_curve.py
Outputs: results/gain_curve.csv, results/gain_fits.json, out/.../gain_curve_<arm>.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import curve_fit, least_squares  # noqa: E402

import dl_io as io  # noqa: E402
from scan_table import cache, channel_mask, drop_of  # noqa: E402

PICKUP_DROPS = (270, 280, 290, 300)
GAP_CM = 0.015
GARF = os.path.join(io.REPO, 'garfield_sim/results/Ar_CF4_iC4H10_88_10_2_CERN_450m.json')


def conv():
    r = json.load(open(os.path.join(io.results_dir(), 'dream_response.json')))
    a_imp = r['beta_0.0']['area_unit_peak_ns_3us']
    return {k: r[f'adc_per_fc_{k}'] * a_imp / io.DT_NS for k in ('600fC', '200fC')}


def collect():
    ev = pd.read_csv(os.path.join(io.results_dir(), 'event_classes.csv'))
    mask = channel_mask()
    rows = []
    subs = sorted(io.list_subruns('run_6', 'scan_drift800'), key=drop_of)
    for sub in subs:
        hv = io.hv_summary('run_6', sub)
        e = ev[(ev.run == 'run_6') & (ev['sub'] == sub)].sort_values('i')
        for feu, (arm, view) in io.feu_table().items():
            d = cache('run_6', sub, feu)
            g = mask[feu]
            for c in ('ded', 'par'):
                sel = (e['cls'] == c).to_numpy()
                if sel.sum() < 3:
                    continue
                a = d['area'][sel][:, g]
                per_ev = a.mean(1)
                hi = (d['rmax_win'][sel][:, g] >= 4090).mean()
                lo = (d['rmin_win'][sel][:, g] <= 5).mean()
                rows.append(dict(sub=sub, drop=drop_of(sub), arm=arm, view=view, feu=feu, cls=c,
                                 V=hv[arm]['resist_vmon'], n_ev=int(sel.sum()), n_ch=int(g.sum()),
                                 S=float(per_ev.mean()), S_sem=float(per_ev.std(ddof=1) / np.sqrt(sel.sum())),
                                 S_rms_ev=float(per_ev.std(ddof=1)), rail_hi=float(hi), rail_lo=float(lo)))
    return pd.DataFrame(rows)


def garfield_alpha():
    g = json.load(open(GARF))
    V = np.array(g['voltages'])
    G = np.array(g['gain_mean'])
    E = V / GAP_CM
    lnG = np.log(G)
    # alpha d = lnG ; alpha = A exp(-B/E)  (p fixed)
    f = lambda E, lnA, B: np.exp(lnA - B / E) * GAP_CM  # noqa: E731
    p, _ = curve_fit(f, E, lnG, p0=[np.log(1e4), 1e5])
    return p, V, G


def model_lnG(V, k, p):
    E = np.asarray(V, float) / GAP_CM
    return k * np.exp(p[0] - p[1] / E) * GAP_CM


def q1_scan(g, sP):
    """Profile chi2 of the gain-1 charge Q1 under a general Townsend-Korff gain,
    G(V) = exp(d * exp(lnA - B d / V)), with lnA and B free (no Garfield input).
    Uses every un-railed sub-run from 235 V up (resistdrop310 excluded), including the pickup
    sub-runs, with the pickup subtraction applied identically to model and data."""
    gg = g[(g.rail_hi < 0.02) & (g['drop'] != 310)].sort_values('V')
    V = gg['V'].to_numpy()
    N = gg['N'].to_numpy()
    sig = np.sqrt(gg['S_sem'].to_numpy() ** 2 + sP ** 2)
    VP = gg[gg['drop'].isin(PICKUP_DROPS)]['V'].to_numpy()
    rows = []
    for q1 in np.geomspace(20, 2e4, 61):           # area units (0.2-190 fC at 600 fC range)
        def res(x):
            lnA, B = x
            lg = lambda v: GAP_CM * np.exp(lnA - B * GAP_CM / v)   # noqa: E731
            Gm = np.exp(lg(V)) - np.mean(np.exp(lg(VP)))
            return (q1 * Gm - N) / sig
        best = None
        for lnA in (6, 7, 8, 9, 10, 12):
            for B in (2e4, 5e4, 1e5, 2e5, 4e5):
                try:
                    s_ = least_squares(res, [lnA, B], bounds=([0, 0], [30, 5e6]))
                except Exception:
                    continue
                if best is None or s_.cost < best.cost:
                    best = s_
        lnA, B = best.x
        lg = lambda v: GAP_CM * np.exp(lnA - B * GAP_CM / v)   # noqa: E731
        rows.append(dict(Q1_area=float(q1), chi2=float(2 * best.cost), lnA=float(lnA), B_V_per_cm=float(B),
                         G225=float(np.exp(lg(225))), G535=float(np.exp(lg(535)))))
    chi = np.array([r['chi2'] for r in rows])
    q = np.array([r['Q1_area'] for r in rows])
    i = int(np.argmin(chi))
    ok = q[chi <= chi[i] + 4]
    return dict(scan=rows, best_Q1_area=float(q[i]), chi2_min=float(chi[i]), ndf=int(len(V) - 3),
                Q1_area_range_dchi2_4=[float(ok.min()), float(ok.max())])


def main():
    cv = conv()
    df = collect()
    df = df[df['drop'] != 210]           # no beam in resistdrop210 (0 of 35 events on an n_TOF pulse)
    out = {}
    pg, Vg, Gg = garfield_alpha()
    out['garfield_korff'] = dict(lnA=pg[0], B_V_per_cm=pg[1], note='alpha = exp(lnA - B/E) per cm, '
                                 'fit to Garfield 400-530 V, 150 um, no Penning')
    nets = []
    for (feu, c), g in df.groupby(['feu', 'cls']):
        g = g.sort_values('V').copy()
        pk = g[g['drop'].isin(PICKUP_DROPS)]
        P = pk['S'].mean()
        sP = max(pk['S'].std(ddof=1), np.sqrt((pk['S_sem'] ** 2).mean()))
        s310 = g[g['drop'] == 310]['S']
        g['P'] = P
        g['sigP'] = sP
        g['N'] = g['S'] - P
        g['N_fC600'] = g['N'] / cv['600fC']
        g['N_fC200'] = g['N'] / cv['200fC']
        g['jump310'] = float(s310.iloc[0] - P) if len(s310) else np.nan
        nets.append(g)
    net = pd.concat(nets)
    net.to_csv(os.path.join(io.results_dir(), 'gain_curve.csv'), index=False, float_format='%.5g')

    fits = {}
    for (feu, c), g in net.groupby(['feu', 'cls']):
        arm, view = io.feu_table()[feu]
        sP = g['sigP'].iloc[0]
        clean = g[(g.rail_hi < 0.02) & (g['N'] > 5 * sP) & ~g['drop'].isin(PICKUP_DROPS + (310,))]
        r = dict(arm=arm, view=view, cls=c, P_area=float(g['P'].iloc[0]), sigP_area=float(sP),
                 P_fC600=float(g['P'].iloc[0] / cv['600fC']), sigP_fC600=float(sP / cv['600fC']),
                 jump310_area=float(g['jump310'].iloc[0]), n_clean=len(clean))
        if len(clean) >= 4:
            V = clean['V'].to_numpy()
            N = clean['N'].to_numpy()
            w = 1 / np.sqrt(clean['S_sem'] ** 2 + sP ** 2).to_numpy() * N
            a, b = np.polyfit(V, np.log(N), 1, w=w)
            r.update(Ve=float(1 / a), lnN0=float(b), Vmin=float(V.min()), Vmax=float(V.max()))
            # local slopes (e-fold per 30-V window)
            r['local_Ve'] = {f'{V[i]:.0f}-{V[i + 3]:.0f}': float((V[i + 3] - V[i]) / np.log(N[i + 3] / N[i]))
                             for i in range(len(V) - 3)}
            # Townsend model with the Garfield alpha shape, scaled by k
            VP = float(g[g['drop'].isin(PICKUP_DROPS)]['V'].mean())
            sig = np.sqrt(clean['S_sem'] ** 2 + sP ** 2).to_numpy()

            def res(x):
                q1, k = x
                Gm = np.exp(model_lnG(V, k, pg)) - np.exp(model_lnG(VP, k, pg))
                return (q1 * Gm - N) / sig
            best = None
            for k0 in (0.8, 1.0, 1.3, 1.7, 2.2, 3.0):
                q0 = N[0] / max(np.exp(model_lnG(V[0], k0, pg)) - 1, 1e-3)
                s = least_squares(res, [q0, k0], bounds=([0, 0.2], [np.inf, 10]))
                if best is None or s.cost < best.cost:
                    best = s
            q1, k = best.x
            J = best.jac
            try:
                cov = np.linalg.inv(J.T @ J) * max(1.0, 2 * best.cost / max(len(V) - 2, 1))
                eq1, ek = np.sqrt(np.diag(cov))
            except np.linalg.LinAlgError:
                eq1 = ek = np.nan
            r.update(townsend=dict(Q1_area=float(q1), Q1_area_err=float(eq1), k=float(k), k_err=float(ek),
                                   Q1_fC600=float(q1 / cv['600fC']), Q1_fC200=float(q1 / cv['200fC']),
                                   chi2=float(2 * best.cost), ndf=int(len(V) - 2), V_pickup=VP,
                                   G_at={f'{v:.0f}': float(np.exp(model_lnG(v, k, pg))) for v in
                                         (225, 250, 275, 300, 335, 385, 435, 485, 535)}))
        if arm == 'A':
            r['q1_scan'] = q1_scan(g, sP)
        fits[f'{feu}_{c}'] = r
    out['fits'] = fits
    out['conv_area_per_fC'] = cv
    json.dump(out, open(os.path.join(io.results_dir(), 'gain_fits.json'), 'w'), indent=1)

    # figures per arm
    for arm in 'ABCD':
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        for feu, (a_, view) in io.feu_table().items():
            if a_ != arm:
                continue
            for c, mk in (('ded', 'o'), ('par', 's')):
                g = net[(net.feu == feu) & (net.cls == c)].sort_values('V')
                col = 'C0' if view == 'x' else 'C3'
                lab = f'{view} {c}'
                ax[0].errorbar(g['V'], g['S'] / cv['600fC'], yerr=g['S_sem'] / cv['600fC'], fmt=mk + '-',
                               color=col, ms=4, lw=0.8, mfc='none' if c == 'par' else col, label=lab)
                pos = g['N'] > 0
                ax[1].errorbar(g['V'][pos], g['N'][pos] / cv['600fC'], yerr=g['sigP'][pos] / cv['600fC'],
                               fmt=mk, color=col, ms=4, mfc='none' if c == 'par' else col, label=lab)
                f = fits.get(f'{feu}_{c}', {})
                if 'Ve' in f:
                    vv = np.linspace(f['Vmin'] - 40, f['Vmax'] + 20, 50)
                    ax[1].plot(vv, np.exp(f['lnN0'] + vv / f['Ve']) / cv['600fC'], '--', color=col, lw=0.7)
                if 'townsend' in f:
                    t = f['townsend']
                    vv = np.linspace(200, 540, 100)
                    Gm = np.exp(model_lnG(vv, t['k'], pg)) - np.exp(model_lnG(t['V_pickup'], t['k'], pg))
                    ax[1].plot(vv, t['Q1_area'] * Gm / cv['600fC'], ':', color=col, lw=0.9)
                ax[1].axhline(g['sigP'].iloc[0] / cv['600fC'], color=col, lw=0.5, ls='-.')
        ax[0].set_ylabel('mean area per channel [fC, 600 fC range]')
        ax[0].set_title(f'chamber {arm}: raw mean integrated flash signal (0.24-3 us)')
        ax[1].set_yscale('log')
        ax[1].set_ylabel('net = area - pickup level [fC, 600 fC range]')
        ax[1].set_title(f'chamber {arm}: net charge; dashed = exp fit, dotted = Townsend (Garfield shape x k)')
        for x in ax:
            x.set_xlabel('resist voltage (vmon) [V]')
            x.grid(alpha=.3, which='both')
            x.legend(fontsize=7)
        plt.tight_layout()
        p = os.path.join(io.out_root(), f'gain_curve_{arm}.png')
        plt.savefig(p, dpi=90)
        plt.close()
        print(p)
    for k, f in fits.items():
        s = {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in f.items() if kk not in ('local_Ve', 'townsend')}
        print(k, s)
        if 'townsend' in f:
            print('    townsend', {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in f['townsend'].items() if kk != 'G_at'})
            print('    G_at', {kk: round(v, 2) for kk, v in f['townsend']['G_at'].items()})
            print('    local Ve', {kk: round(v, 1) for kk, v in f['local_Ve'].items()})
        if 'q1_scan' in f:
            qs = f['q1_scan']
            print('    Q1 scan (free Korff): best', round(qs['best_Q1_area'] / cv['600fC'], 2), 'fC, chi2',
                  round(qs['chi2_min'], 1), '/', qs['ndf'], ' dchi2<4 range [fC600]',
                  [round(x / cv['600fC'], 2) for x in qs['Q1_area_range_dchi2_4']])
            for rr in qs['scan'][::6]:
                print('       Q1 %.2f fC chi2 %.1f G535 %.3g G225 %.3g' % (rr['Q1_area'] / cv['600fC'], rr['chi2'],
                                                                     rr['G535'], rr['G225']))


if __name__ == '__main__':
    main()
