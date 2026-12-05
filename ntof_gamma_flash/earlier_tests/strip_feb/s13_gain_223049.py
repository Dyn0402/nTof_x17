#!/usr/bin/env python
"""s13_gain_223049.py -- charge per bunch of MGAS_2 against the resist voltage in run 223049, with the
resist-supply current of DREAM run_131 per plateau (median over the plateau after 60 s), and the
dedicated/parasitic ratio. Reads results/run223049_plateaus.csv (s06) and the HV monitor CSVs.
Writes results/gain_223049.csv and fig/gain_223049.png."""
import sys, os, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE, FIG, RES


def main():
    df = pd.read_csv(f'{RES}/run223049_plateaus.csv')
    hv = []
    for f in sorted(glob.glob(f'{BASE}/hv/run_131/resist_*/hv_monitor.csv')):
        d = pd.read_csv(f); sub = f.split('/')[-2]
        r = float(sub.split('_')[1][:-1]); dr = float(sub.split('_')[3][:-1])
        d['dt'] = pd.to_datetime(d.timestamp); d = d[d.dt > d.dt.min() + pd.Timedelta('60s')]
        hv.append(dict(resist=r, drift=dr, imon_uA=float(d['2:0 imon'].median()), imon_drift_uA=float(d['5:0 imon'].median())))
    hv = pd.DataFrame(hv)
    g = df.pivot_table(index=['resist', 'drift'], columns='cls', values='q_mean_minus_null_pC').reset_index()
    g = g.merge(hv, on=['resist', 'drift'], how='left')
    g['ded_over_par'] = g['D'] / g['P']
    g.to_csv(f'{RES}/gain_223049.csv', index=False)
    print(g.round(3).to_string())
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for dd, mk in ((1000, 'o'), (500, 's')):
        s = g[g.drift == dd].sort_values('resist')
        ax.semilogy(s.resist, np.clip(s.D, 1, None), mk + '-', color='C0', label=f'dedicated, drift {dd} V')
        ax.semilogy(s.resist, np.clip(s.P, 1, None), mk + '--', color='C3', label=f'parasitic, drift {dd} V')
    ax.axhspan(1, 40, color='gray', alpha=.2, label='scatter of the null (|q| < 40 pC)')
    ax2 = ax.twinx()
    for dd, mk in ((1000, 'o'), (500, 's')):
        s = g[g.drift == dd].sort_values('resist')
        ax2.plot(s.resist, s.imon_uA, mk + ':', color='k', ms=3, label=f'resist current, drift {dd} V')
    ax.set_xlabel('resist voltage (V)'); ax.set_ylabel('mean charge per bunch, 11.5-16 us, minus null (pC into 50 ohm)')
    ax2.set_ylabel('resist supply current (uA)')
    ax.legend(fontsize=7, loc='upper left'); ax2.legend(fontsize=7, loc='lower right')
    ax.set_title('Run 223049 (DREAM run_131), MGAS_2: charge per bunch against HV')
    plt.tight_layout(); plt.savefig(f'{FIG}/gain_223049.png', dpi=90)


if __name__ == '__main__':
    main()
