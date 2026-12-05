#!/usr/bin/env python
"""hvscan.py -- Q4: resist-voltage dependence of the flash charge (Ar/CF4/iC4H10 88/10/2).

Two scans, PS-pickup trigger, DREAM 200 fC, 76 ns peaking, 500 x 20 ns, latency 12, no target:
  A. runs 30-33, 30 Nov 09:27-10:03, MMs horizontal on the floor: resist HVs at nominal, -5, -10, -15 V
     (all resists together; the nominal values are not written down for that morning).
  B. runs 49-55, 30 Nov 17:08-18:12, MMs vertical: strip R1=R2 500 -> 470 V and plein R2 470 -> 440 V in 5 V
     steps (the logbook line for run 54 says strip R2 485 V, which we take as a typo for 475 V; the fit is
     repeated without run 54).
Observable: the mean flash charge per channel per connector over all flash events (fC; lower bound when channels
rail). Railed channels flatten the curve, so besides the fit over all points we fit only the points where the
connector's rail fraction is below 5 % ("low-rail fit"), and list the local e-folding between neighbouring points. The fit is ln Q = a + V / V_e, weighted by the statistical error of each point
(event-to-event spread / sqrt(N)); V_e is the e-folding voltage. Strip-board connectors 1-4 follow the strip
voltage, plein connectors 5-7 the plein voltage. Scan A uses dV = 0, -5, -10, -15 V.
Writes results/hvscan.csv (points), results/hvscan_fit.csv, out/hvscan/hvscan.png.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nov_io as io  # noqa: E402
from distance import per_event  # noqa: E402

SCAN_A = {30: 0, 31: -5, 32: -10, 33: -15}
SCAN_B_STRIP = {49: 500, 50: 495, 51: 490, 52: 485, 53: 480, 54: 475, 55: 470}
SCAN_B_PLEIN = {49: 470, 50: 465, 51: 460, 52: 455, 53: 450, 54: 445, 55: 440}
RAIL_MAX = 0.05


def points():
    rows = []
    for scan, runs in (('A', SCAN_A), ('B', SCAN_B_STRIP)):
        for r in runs:
            e = per_event(r)
            for k in range(1, 8):
                sl = slice((k - 1) * 64, k * 64)
                qe = e['q3'][:, sl].mean(axis=1)
                board = 'strip' if k <= 4 else 'plein'
                if scan == 'A':
                    v = SCAN_A[r]
                else:
                    v = SCAN_B_STRIP[r] if board == 'strip' else SCAN_B_PLEIN[r]
                rows.append(dict(scan=scan, run=r, conn=k, board=board, V=v, n=len(qe), q=qe.mean(),
                                 q_err=qe.std() / np.sqrt(len(qe)), rail=e['rail'][:, sl].mean(),
                                 q_unrailed=e['q3'][:, sl][~e['rail'][:, sl]].mean()))
    return pd.DataFrame(rows)


def fit(d):
    x, y = d.V.values.astype(float), np.log(d.q.values)
    w = (d.q / d.q_err).values ** 2
    A = np.vstack([np.ones_like(x), x]).T
    W = np.diag(w)
    cov = np.linalg.inv(A.T @ W @ A)
    p = cov @ A.T @ W @ y
    chi2 = float(((y - A @ p) ** 2 * w).sum())
    s = p[1]
    return dict(slope=s, Ve=1 / s, Ve_err=np.sqrt(cov[1, 1]) / s ** 2, chi2=chi2, ndf=len(x) - 2)


def main():
    df = points()
    df.to_csv(os.path.join(io.results_dir(), 'hvscan.csv'), index=False)
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, scan in enumerate(('A', 'B')):
        for k in range(1, 8):
            d = df[(df.scan == scan) & (df.conn == k)].sort_values('V')
            ok = d.rail.max() < RAIL_MAX
            f = fit(d) if (d.q > 0).all() else None
            if f:
                f2 = fit(d[d.run != 54]) if scan == 'B' else f
                lo = d[d.rail < RAIL_MAX]
                fl = fit(lo) if len(lo) >= 3 else dict(Ve=np.nan, Ve_err=np.nan, chi2=np.nan, ndf=0)
                loc = np.diff(d.V.values) / np.diff(np.log(d.q.values))
                rows.append(dict(scan=scan, conn=k, board=d.board.iloc[0], used=ok, rail_max=d.rail.max(),
                                 q_top=d.q.iloc[-1], **f, Ve_no54=f2['Ve'],
                                 lowrail_V=f'{lo.V.min()}..{lo.V.max()}' if len(lo) else '', lowrail_npts=len(lo),
                                 Ve_lowrail=fl['Ve'], Ve_lowrail_err=fl['Ve_err'],
                                 chi2_lowrail=fl['chi2'], ndf_lowrail=fl['ndf'],
                                 local_Ve=' '.join(f'{x:.1f}' for x in loc)))
            ax[i].errorbar(d.V, d.q, d.q_err, marker='o' if ok else 'x', ls='-' if ok else ':',
                           label=f'c{k} ({d.board.iloc[0]}){"" if ok else " railed"}')
        ax[i].set_yscale('log')
        ax[i].set_xlabel('resist voltage change (V)' if scan == 'A' else 'resist voltage (V): strip 470-500, plein 440-470')
        ax[i].set_ylabel('mean flash charge per channel (fC)')
        ax[i].set_title(f'scan {scan}: runs {"30-33" if scan == "A" else "49-55"}', fontsize=9)
        ax[i].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(io.out_dir('hvscan'), 'hvscan.png'), dpi=120)
    fr = pd.DataFrame(rows)
    fr.to_csv(os.path.join(io.results_dir(), 'hvscan_fit.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(df.round(3).to_string())
        print(fr.round(2).to_string())


if __name__ == '__main__':
    main()
