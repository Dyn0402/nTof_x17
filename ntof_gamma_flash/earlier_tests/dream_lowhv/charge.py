"""charge.py -- total flash charge per channel against the resist voltage, per configuration, and the
comparison at a common voltage: distance (20 vs 55 cm), target, gap, frame.

For every cached sub-run at the configuration's nominal drift voltage: the mean over live channels of the
dedicated-pulse (and parasitic-pulse) area, minus the same in the run's 0 V / 0 V pickup sub-run, in fC
(600 fC range, 104.5 ADC x sample per fC), divided by the mean matched PS intensity of those pulses
(per 1e12 protons). Window 0.4-3 us (6, 11 mm) or 0.4-6 us (30 mm). Points with upper-rail fraction
> 2 % or net charge < 15 fC per channel are not fitted. ln Q = a + (V - V0) / lambda is fitted per
configuration and view; Q(V0) at the common V0 is the comparison number, with the error from the fit
(scaled by sqrt(chi2/ndf)). A second fit leaves the voltage-independent level free instead of
subtracting the 0 V sub-run: q(V) = P + Q0 exp((V - V0) / lambda) (fit3).

    ../../../.venv/bin/python charge.py
Outputs: results/charge_points.csv, results/charge_fits.csv, out/charge_vs_V.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lh_io as io  # noqa: E402
import reduce as rd  # noqa: E402
import scan  # noqa: E402
import flashprofile as pf  # noqa: E402
from configs import CONF, sub as subname  # noqa: E402

FC = scan.ADC_AREA_PER_FC
V0 = {6: 450, 11: 450, 30: 380}


def points(key, cfg):
    run, dr = cfg['run'], cfg['drift_V']
    win = 'area_w6' if cfg['gap_mm'] >= 30 else 'area_w3'
    Vs = pf.volts(run, dr)
    rows = []
    for feu in (4, 5):
        live = scan.live_mask('feb', run, subname(Vs[0], dr), feu)
        pk = rd.load('feb', *cfg['pickup'], feu) if cfg['pickup'] and os.path.exists(
            rd.cache_path('feb', *cfg['pickup'], feu)) else None
        for V in Vs:
            d = rd.load('feb', run, subname(V, dr), feu)
            cl = scan.classes(d['e10'])
            for c in ('ded', 'par'):
                m = cl == c
                if m.sum() < 5:
                    continue
                q = d[win][m][:, live].mean(1) / FC
                p = pk[win][scan.classes(pk['e10']) == c][:, live].mean() / FC if pk is not None else np.nan
                e10 = d['e10'][m]
                rows.append(dict(key=key, run=run, feu=feu, cls=c, V=V, n=int(m.sum()), q_fC=float(q.mean()),
                                 q_err=float(q.std(ddof=1) / np.sqrt(m.sum())), pickup_fC=float(p),
                                 net_fC=float(q.mean() - p), e10=float(np.nanmean(e10)),
                                 net_per_1e12=float((q.mean() - p) / np.nanmean(e10) * 100),
                                 rail=float(d['rail_hi'][m][:, live].mean()), ev_rms=float(q.std() / q.mean())))
    return pd.DataFrame(rows)


def fit3(df, V0_):
    """q_gross(V) = P + Q0 exp((V - V0)/lambda): the voltage-independent level P (pickup, and any
    charge that does not grow with the gain) is a free parameter, so no 0 V sub-run is needed."""
    from scipy.optimize import least_squares
    ok = (df.rail < 0.02)
    d = df[ok]
    if len(d) < 4:
        return None
    x = d.V.to_numpy() - V0_
    y = d.q_fC.to_numpy()
    e = np.sqrt(d.q_err.to_numpy() ** 2 + (0.01 * y) ** 2)
    f = lambda p: (p[0] + p[1] * np.exp(x / p[2]) - y) / e  # noqa: E731
    s = least_squares(f, [0.0, max(y.max() / 3, 1), 38.0], bounds=([-200, 0, 5], [200, 1e5, 200]))
    J = s.jac
    ndf = max(len(x) - 3, 1)
    chi = 2 * s.cost / ndf
    try:
        cov = np.linalg.inv(J.T @ J) * max(chi, 1)
        er = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        er = np.full(3, np.nan)
    e10 = float(np.average(d.e10, weights=d.n))
    return dict(P_fC=float(s.x[0]), P_err=float(er[0]), Q0_fC=float(s.x[1]), Q0_err=float(er[1]),
                Q0_per_1e12_free=float(s.x[1] / e10 * 100), efold3_V=float(s.x[2]), efold3_err=float(er[2]),
                chi2ndf3=float(chi), e10_mean=e10)


def fit(df, V0_):
    ok = (df.rail < 0.02) & (df.net_fC > 15)
    d = df[ok]
    if len(d) < 3:
        return None
    x = d.V.to_numpy() - V0_
    y = np.log(d.net_per_1e12.to_numpy())
    e = np.sqrt((d.q_err / d.net_fC) ** 2 + 0.01 ** 2).to_numpy()
    A = np.vstack([np.ones(len(x)), x]).T
    W = 1 / e ** 2
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    p = cov @ (A.T @ (W * y))
    chi = float(np.sum(W * (y - A @ p) ** 2) / max(len(x) - 2, 1))
    cov *= max(chi, 1)
    return dict(Q0_per_1e12=float(np.exp(p[0])), Q0_rel_err=float(np.sqrt(cov[0, 0])),
                efold_V=float(1 / p[1]), efold_err=float(np.sqrt(cov[1, 1]) / p[1] ** 2), chi2ndf=chi, npts=len(x),
                Vmin=int(d.V.min()), Vmax=int(d.V.max()))


def main():
    P, F = [], []
    for key, cfg in CONF.items():
        try:
            df = points(key, cfg)
        except Exception as e:  # noqa: BLE001
            print('skip', key, e)
            continue
        if df.empty:
            continue
        P.append(df)
        for feu in (4, 5):
            for c in ('ded', 'par'):
                f = fit(df[(df.feu == feu) & (df.cls == c)], V0[cfg['gap_mm']])
                if f is None:
                    continue
                f3 = fit3(df[(df.feu == feu) & (df.cls == c)], V0[cfg['gap_mm']])
                if f3 is not None:
                    f.update(f3)
                f.update(key=key, feu=feu, cls=c, V0=V0[cfg['gap_mm']], gap_mm=cfg['gap_mm'], dist_cm=cfg['dist_cm'],
                         target=cfg['target'], frame=cfg['frame'], run=cfg['run'])
                F.append(f)
    P = pd.concat(P)
    F = pd.DataFrame(F)
    P.to_csv(os.path.join(io.results_dir(), 'charge_points.csv'), index=False, float_format='%.4g')
    F.to_csv(os.path.join(io.results_dir(), 'charge_fits.csv'), index=False, float_format='%.4g')
    pd.set_option('display.width', 250)
    print(F[['key', 'feu', 'cls', 'V0', 'Q0_per_1e12', 'Q0_rel_err', 'efold_V', 'efold_err', 'chi2ndf', 'npts', 'Vmin',
             'Vmax', 'P_fC', 'P_err', 'Q0_per_1e12_free', 'Q0_err', 'efold3_V', 'efold3_err', 'chi2ndf3']].round(3).to_string())
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    for j, feu in enumerate((4, 5)):
        for key in P.key.unique():
            d = P[(P.key == key) & (P.feu == feu) & (P.cls == 'ded')]
            ok = d.rail < 0.02
            ln = axs[j].plot(d.V[ok], d.net_per_1e12[ok], 'o-', ms=3, lw=1, label=key)
            axs[j].plot(d.V[~ok], d.net_per_1e12[~ok], 'x', color=ln[0].get_color(), ms=4)
        axs[j].set_yscale('log')
        axs[j].set_xlabel('resist voltage [V]')
        axs[j].set_ylabel('net flash charge per channel per 1e12 protons [fC] (dedicated)')
        axs[j].set_title(f'FEU {feu} ({"vertical" if feu == 4 else "horizontal"} coordinate); x = rail > 2 %')
        axs[j].grid(alpha=.3, which='both')
        axs[j].legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(io.out_root(), 'charge_vs_V.png'), dpi=85)


if __name__ == '__main__':
    main()
