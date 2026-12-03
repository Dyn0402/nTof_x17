"""timeprofile.py -- deliverable 5: the arrival-time profile of the flash charge.

For chambers A and D (B and C are railed by pickup at every voltage) and each view, the class-mean
waveform is averaged over the live connectors (evwf_con; dead connectors excluded). The pickup
template is the same average over resistdrop270-300; the charge waveform C(V, t) = W(V, t) -
pickup(t). Its shape is compared across voltages and between views and chambers.

Each C(V, t) is fitted with the DREAM response (shaper model of MX17_Geant, 180 ns, 50 us CSA,
beta = 0) to a current that is constant between t0 and t0 + T (uniform ionisation along the gap
drifting at constant velocity gives a rectangular arrival profile), times an amplitude. T is the
apparent drift time of the gap; v = 30 mm / T is compared with Magboltz for Ar/CF4/iC4H10
88/10/2 at 267 V/cm (garfield_sim/results/drift_velocity_beamtest_cf4_CERN.json, dry: ~81 um/ns
-> 0.37 us; 1 % water: ~20 um/ns at 233 V/cm).

    ../../.venv/bin/python timeprofile.py
Outputs: results/timeprofile_fits.csv, out/.../timeprofile_<arm>.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

import dl_io as io  # noqa: E402
from scan_table import cache, channel_mask, drop_of  # noqa: E402

sys.path.insert(0, os.path.expanduser('~/PycharmProjects/MX17_Geant'))
from response.dream.shaper import DreamShaper  # noqa: E402

PICKUP_DROPS = (270, 280, 290, 300)
SHOW_DROPS = (60, 80, 100, 120, 140, 160, 180, 200, 230)
FIT_DROPS = tuple(d for d in range(60, 240, 10) if d != 210)   # 210: no beam
SH = DreamShaper(reg1=0xD023, reg1_hi=0x891F, reg6=0xFFFF, pzc_residual=0.0, dt_ns=1.0, t_max_ns=12000.0)


def live_connectors(feu, mask):
    g = mask[feu].reshape(8, 64)
    return [k for k in range(8) if g[k].mean() > 0.5]


_CACHE = {}


def _load(sub, feu):
    if (sub, feu) not in _CACHE:
        d = cache('run_6', sub, feu)
        _CACHE[(sub, feu)] = dict(evwf_con=d['evwf_con'], rmax_win=d['rmax_win'])
    return _CACHE[(sub, feu)]


def class_wave(sub, feu, cls, ev, cons):
    d = _load(sub, feu)
    e = ev[(ev.run == 'run_6') & (ev['sub'] == sub)].sort_values('i')
    sel = (e['cls'] == cls).to_numpy()
    w = d['evwf_con'][sel][:, cons, :].mean(1)     # [ev, NS]
    rail = (d['rmax_win'][sel] >= 4090).mean()
    return w.mean(0), w.std(0, ddof=1) / np.sqrt(sel.sum()), rail


_TT = np.arange(0, 12000.0, 1.0)
_H = np.concatenate([[0.0], np.cumsum(SH.h[:len(_TT) - 1])])   # step response (unit-peak impulse h, 1 ns)


def _step(x):
    return np.interp(x, _TT, _H, left=0.0, right=_H[-1])


def model(t_samp_ns, amp, t0, T):
    """Response to a unit-area rectangular current on [t0, t0 + T]: (H(t - t0) - H(t - t0 - T)) / T."""
    T = max(T, 1.0)
    return amp * (_step(t_samp_ns - t0) - _step(t_samp_ns - t0 - T)) / T


def fit(t, c, err):
    best = None
    for T0 in (200, 400, 700, 1000, 1500):
        for t00 in (250, 350, 450):
            s = least_squares(lambda p: (model(t, *p) - c) / err, [max(c.max(), 1.0), t00, T0],
                              bounds=([0, 0, 20], [np.inf, 2000, 4000]))
            if best is None or s.cost < best.cost:
                best = s
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(1, 2 * best.cost / (len(t) - 3))
        e = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        e = [np.nan] * 3
    return best.x, e, 2 * best.cost / (len(t) - 3)


def main():
    ev = pd.read_csv(os.path.join(io.results_dir(), 'event_classes.csv'))
    mask = channel_mask()
    t = np.arange(io.NS) * io.DT_NS
    win = (t >= 200) & (t < 4000)
    rows = []
    vdr = json.load(open(os.path.join(io.REPO, 'garfield_sim/results/drift_velocity_beamtest_cf4_CERN.json')))
    E = np.array([p['E_Vcm'] for p in vdr['points']])
    v = np.array([p['v_um_per_ns'] for p in vdr['points']])
    v267 = float(np.interp(800 / 3.0, E, v))
    for arm in ('A', 'D'):
        fig, ax = plt.subplots(2, 3, figsize=(17, 8))
        for j, (feu, (a_, view)) in enumerate([(f, av) for f, av in sorted(io.feu_table().items()) if av[0] == arm]):
            cons = live_connectors(feu, mask)
            for c in ('ded', 'par'):
                P = np.mean([class_wave(f'scan_drift800_resistdrop{d}', feu, c, ev, cons)[0] for d in PICKUP_DROPS], 0)
                Pe = np.std([class_wave(f'scan_drift800_resistdrop{d}', feu, c, ev, cons)[0] for d in PICKUP_DROPS], 0)
                for d in FIT_DROPS:
                    sub = f'scan_drift800_resistdrop{d}'
                    if not os.path.exists(os.path.join(io.data_root(), 'cache', 'run_6', f'{sub}_feu{feu}.npz')):
                        continue
                    w, we, rail = class_wave(sub, feu, c, ev, cons)
                    C = w - P
                    err = np.sqrt(we ** 2 + Pe ** 2 + 1.0)
                    V = io.hv_summary('run_6', sub)[arm]['resist_vmon']
                    p, e, chi = fit(t[win], C[win], err[win])
                    pk = int(np.argmax(C[win]))
                    tw = t[win]
                    above = np.flatnonzero(C[win] > 0.5 * C[win].max())
                    on = np.flatnonzero(C[win] > 0.1 * C[win].max())
                    rows.append(dict(arm=arm, view=view, feu=feu, cls=c, drop=d, V=V, rail_hi=rail,
                                     amp_peak_adc=float(C[win].max()), t_peak_ns=float(tw[pk]),
                                     t10_ns=float(tw[on[0]]) if len(on) else np.nan,
                                     fwhm_ns=float(tw[above[-1]] - tw[above[0]]) if len(above) else np.nan,
                                     fit_t0_ns=p[1], fit_t0_err=e[1], fit_T_ns=p[2], fit_T_err=e[2],
                                     fit_amp=p[0], chi2ndf=chi, area_adc_samples=float(C[win].sum())))
                    if c == 'ded' and d in SHOW_DROPS:
                        col = plt.get_cmap('plasma')(SHOW_DROPS.index(d) / len(SHOW_DROPS))
                        ax[0, j].plot(t / 1000, C / max(C[win].max(), 1), color=col, lw=1, label=f'{V:.0f} V')
                        if d == 120 or (arm == 'D' and d == 150):
                            ax[1, j].plot(t / 1000, C, 'k', lw=1, label=f'data {V:.0f} V')
                            ax[1, j].plot(t[win] / 1000, model(t[win], *p), 'r--', lw=1,
                                          label=f'rect current t0={p[1]:.0f} T={p[2]:.0f} ns')
                            ax[1, j].plot(t / 1000, P, color='0.5', lw=0.8, label='pickup template')
            ax[0, j].set_title(f'{arm} {view}: charge waveform (data - pickup), peak-normalised, ded')
            ax[0, j].set_xlim(0, 4)
            ax[0, j].set_ylim(-0.6, 1.1)
            ax[1, j].set_xlim(0, 4)
            for x in ax[:, j]:
                x.grid(alpha=.3)
                x.legend(fontsize=6)
                x.set_xlabel('t [us] (window start = PS-pickup trigger)')
        # x vs y overlay at one voltage
        dsel = 120 if arm == 'A' else 150
        for feu, (a_, view) in sorted(io.feu_table().items()):
            if a_ != arm:
                continue
            cons = live_connectors(feu, mask)
            P = np.mean([class_wave(f'scan_drift800_resistdrop{d}', feu, 'ded', ev, cons)[0] for d in PICKUP_DROPS], 0)
            w = class_wave(f'scan_drift800_resistdrop{dsel}', feu, 'ded', ev, cons)[0]
            C = w - P
            ax[0, 2].plot(t / 1000, C / C[win].max(), lw=1, label=f'{view} view')
        ax[0, 2].set_xlim(0, 4)
        ax[0, 2].set_title(f'{arm}: x vs y, resistdrop{dsel}, ded')
        ax[0, 2].grid(alpha=.3)
        ax[0, 2].legend(fontsize=7)
        ax[1, 2].axis('off')
        plt.tight_layout()
        p = os.path.join(io.out_root(), f'timeprofile_{arm}.png')
        plt.savefig(p, dpi=85)
        plt.close()
        print(p)
    df = pd.DataFrame(rows)
    df['v_um_ns_30mm'] = 30000.0 / df['fit_T_ns']
    df.to_csv(os.path.join(io.results_dir(), 'timeprofile_fits.csv'), index=False, float_format='%.4g')
    pd.set_option('display.width', 220)
    print('Magboltz dry v(267 V/cm) =', round(v267, 1), 'um/ns -> T(30 mm) =', round(30000 / v267), 'ns')
    print(df[(df.rail_hi < 0.02) & (df.cls == 'ded')][['arm', 'view', 'drop', 'V', 'amp_peak_adc', 't10_ns', 't_peak_ns',
                                                      'fwhm_ns', 'fit_t0_ns', 'fit_T_ns', 'fit_T_err', 'chi2ndf']].to_string())


if __name__ == '__main__':
    main()
