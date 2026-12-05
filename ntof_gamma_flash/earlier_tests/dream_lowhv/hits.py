"""hits.py -- question (3), secondary: the rate of single deposits after the flash, 1.5-10 us, against time,
for the targets, with He/Eth (6 mm and 30 mm gaps).

A deposit is a post-flash hit of reduce.py (local maximum, > 120 ADC above pedestal) that also rises at
least DA ADC above its own baseline 120-160 ns earlier (hit_base), so the slow flash tail does not count.
Rate = hits per dedicated pulse per live channel per us, in 0.2 us bins, at one resist voltage common to
the configurations of a series. The time axis is the DREAM window time; the flash current starts at
t_flash ~ 0.55 us (timeprof.py), so the neutron time of flight is t - t_flash + L/c with L = 19.5 m
(EAR2 flight path to the target; the chamber is ~0.2 m off the beam axis, so a neutron scattered from
the target adds < 1 % to the path). The neutron energy on the top axis is the kinetic energy for that
time of flight. This assumes the deposits are made by neutrons from the beam pulse arriving at the
target; it does not identify the particle.

    ../../../.venv/bin/python hits.py
Outputs: results/hits_rate.csv, out/hits_rate_vs_t.png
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
from configs import CONF, sub as subname  # noqa: E402

DA = 150
T_FLASH = 550.0
L_M = 19.5
MN = 939.565
EDGES = np.arange(1.5, 10.01, 0.2)

SERIES = {
    '6 mm carbon frame, 20 cm, 450 V': (450, ['cf6_empty_20', 'cf6_carbon_20', 'cf6_b4c_20', 'cf6_lead_20']),
    '6 mm carbon frame, 55 cm, 470 V': (470, ['cf6_lead_55', 'cf6_b4c_55', 'cf6_b4c_55b']),
    '6 mm Al frame, 20 cm, 450 V': (450, ['al6_carbon_20', 'al6_b4c_20', 'al6_lead_20']),
    '30 mm Al frame, 20 cm, 380 V': (380, ['al30_none_20', 'al30_carbon_20', 'al30_b4c_20', 'al30_lead_20']),
}


def e_of_t(t_us):
    tof = (t_us * 1000 - T_FLASH) * 1e-9 + L_M / 2.998e8
    beta = L_M / tof / 2.998e8
    return MN * (1 / np.sqrt(1 - beta ** 2) - 1)


def rate(key, V):
    cfg = CONF[key]
    s = subname(V, cfg['drift_V'])
    out = {}
    for feu in (4, 5):
        if not os.path.exists(rd.cache_path('feb', cfg['run'], s, feu)):
            return None
        d = rd.load('feb', cfg['run'], s, feu)
        live = scan.live_mask('feb', cfg['run'], s, feu)
        ded = np.flatnonzero(scan.classes(d['e10']) == 'ded')
        m = np.isin(d['hit_ev'], ded) & live[d['hit_ch']] & (d['hit_a'] - d['hit_base'] > DA)
        h, _ = np.histogram(d['hit_s'][m] * 0.02, EDGES)
        out[feu] = (h / (len(ded) * live.sum() * 0.2), np.sqrt(h) / (len(ded) * live.sum() * 0.2), len(ded))
    return out


def main():
    rows = []
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    tc = 0.5 * (EDGES[1:] + EDGES[:-1])
    for ax, (title, (V, keys)) in zip(axs.flat, SERIES.items()):
        for key in keys:
            r = rate(key, V)
            if r is None:
                continue
            y = 0.5 * (r[4][0] + r[5][0])
            e = 0.5 * np.sqrt(r[4][1] ** 2 + r[5][1] ** 2)
            ax.errorbar(tc, y, e, marker='o', ms=2, lw=1, label=f"{key} ({CONF[key]['target']}, n={r[4][2]})")
            for i in range(len(tc)):
                rows.append(dict(series=title, key=key, V=V, t_us=tc[i], E_MeV=e_of_t(tc[i]), rate_4=r[4][0][i],
                                 rate_5=r[5][0][i], rate=y[i], err=e[i], n_ded=r[4][2]))
        ax.set_yscale('log')
        ax.set_xlabel('t in DREAM window [us]')
        ax.set_ylabel('deposits per pulse per channel per us')
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3, which='both')
        ax.legend(fontsize=7)
        top = ax.secondary_xaxis('top', functions=(lambda t: t, lambda t: t))
        ticks = [2, 3, 4, 6, 8, 10]
        top.set_ticks(ticks)
        top.set_xticklabels([f'{e_of_t(t):.2g}' for t in ticks])
        top.set_xlabel('neutron energy for that time of flight [MeV]', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(io.out_root(), 'hits_rate_vs_t.png'), dpi=85)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(io.results_dir(), 'hits_rate.csv'), index=False, float_format='%.4g')
    # summary: integrated rate in three time ranges, ratio to the series' first config
    for (series, key), g in df.groupby(['series', 'key'], sort=False):
        parts = []
        for a, b in [(1.5, 3), (3, 6), (6, 10)]:
            x = g[(g.t_us > a) & (g.t_us < b)]
            parts.append(f'{a}-{b} us ({e_of_t(b):.2g}-{e_of_t(a):.2g} MeV): {x.rate.mean():.4f}')
        print(f'{series:34s} {key:15s} ' + ' | '.join(parts))


if __name__ == '__main__':
    main()
