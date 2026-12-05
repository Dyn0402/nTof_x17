#!/usr/bin/env python
"""targets.py -- Q2: flash charge with different objects in the beam, at matched HV and DREAM configuration.

Block 1 (1-4 Dec, MMs vertical, HV plein R2 460 V / strip R1,R2 490 V / drifts 600 V, set 1 Dec and never
changed in the logbook; DREAM 200 fC range, 76 ns peaking, 50 us CSA, 500 x 20 ns, latency 12):
  none        runs 58, 59   (1 Dec 17:56-18:26)
  3He in Al   run 62        (2 Dec 17:33, "gas tube at 2 bar with aluminum container")
  Pb          run 63        (2 Dec 19:38, overnight; 4 of 23 files read, spread over the run)
  Au          run 64        (3 Dec 12:42)
  Al + C      runs 69, 72   (3 Dec 18:53 and 4 Dec 10:41: "the aluminum container wrapped in carbon fiber,
                             same as the real target, without the He3")
Block 2 (30 Nov, MMs vertical just after the access, same DREAM settings, HV not recorded exactly for 35-37:
  plein R2 465 / strip 495 V after the 11:35 pedestals; "I think HVs were changed here" to 470/500 before 40):
  cap on the beam pipe   run 35
  none                   runs 36, 37 (cap removed), 39
Connector 6 (plein y, first connector) was moved to the n_TOF DAQ before run 68, so every comparison uses the
six connectors 1-5 and 7 only.

Per set: the mean charge per channel over all flash events (fC, lower bound since railed channels are clipped),
its statistical error, the rail fraction, the ratio to 'none' with errors (statistical, from the event spread),
the Q-Q ratio (10-90th percentiles of the per-event sum), and the within-run stability (per file).
Writes results/targets.csv, results/targets_qq.csv, out/targets/targets.png.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import nov_io as io  # noqa: E402
from distance import per_event  # noqa: E402

KEEP = [1, 2, 3, 4, 5, 7]
CH = np.concatenate([np.arange((k - 1) * 64, k * 64) for k in KEEP])
SETS = {'none (58+59)': [58, 59], '3He/Al (62)': [62], 'Pb (63)': [63], 'Au (64)': [64],
        'Al+C (69)': [69], 'Al+C (72)': [72], 'Al+C (69+72)': [69, 72],
        'cap on pipe (35)': [35], 'none 30 Nov (36+37)': [36, 37], 'none 30 Nov (39)': [39]}
REF = {'none (58+59)': ['3He/Al (62)', 'Pb (63)', 'Au (64)', 'Al+C (69)', 'Al+C (72)', 'Al+C (69+72)'],
       'none 30 Nov (36+37)': ['cap on pipe (35)', 'none 30 Nov (39)'],
       'Al+C (69+72)': ['3He/Al (62)']}
rng = np.random.default_rng(2)


def main():
    ev = {}
    for name, runs in SETS.items():
        parts = [per_event(r) for r in runs]
        q = np.concatenate([p['q3'][:, CH] for p in parts])
        rail = np.concatenate([p['rail'][:, CH] for p in parts])
        ev[name] = dict(qe=q.mean(axis=1), rail=rail.mean(), n=len(q),
                        per_conn=[q[:, i * 64:(i + 1) * 64].mean() for i in range(len(KEEP))],
                        rail_conn=[rail[:, i * 64:(i + 1) * 64].mean() for i in range(len(KEEP))])
    rows = []
    for name, e in ev.items():
        rows.append(dict(set=name, n_flash=e['n'], q_mean_fC=e['qe'].mean(),
                         q_err=e['qe'].std() / np.sqrt(e['n']), q_median_fC=np.median(e['qe']),
                         rel_rms=e['qe'].std() / e['qe'].mean(), rail_frac=e['rail'],
                         **{f'c{k}_fC': v for k, v in zip(KEEP, e['per_conn'])},
                         **{f'c{k}_rail': v for k, v in zip(KEEP, e['rail_conn'])}))
    df = pd.DataFrame(rows).set_index('set')
    rat, qq = [], []
    for ref, others in REF.items():
        for o in others:
            a, b = ev[o]['qe'], ev[ref]['qe']
            r = a.mean() / b.mean()
            err = r * np.hypot(a.std() / np.sqrt(len(a)) / a.mean(), b.std() / np.sqrt(len(b)) / b.mean())
            pc = np.array(ev[o]['per_conn']) / np.array(ev[ref]['per_conn'])
            rat.append(dict(set=o, ref=ref, ratio=r, err=err, conn_ratio_min=pc.min(), conn_ratio_max=pc.max(),
                            rail=ev[o]['rail'], rail_ref=ev[ref]['rail']))
            for p in range(10, 91, 20):
                qq.append(dict(set=o, ref=ref, pct=p, ratio=np.percentile(a, p) / np.percentile(b, p)))
    rat = pd.DataFrame(rat)
    qq = pd.DataFrame(qq)
    df.to_csv(os.path.join(io.results_dir(), 'targets.csv'))
    rat.to_csv(os.path.join(io.results_dir(), 'targets_ratios.csv'), index=False)
    qq.to_csv(os.path.join(io.results_dir(), 'targets_qq.csv'), index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(df[['n_flash', 'q_mean_fC', 'q_err', 'q_median_fC', 'rel_rms', 'rail_frac']].round(3).to_string())
        print(rat.round(3).to_string())
        print(qq.pivot_table(index=['set', 'ref'], columns='pct', values='ratio').round(2).to_string())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    names = list(SETS)
    y = [ev[n]['qe'].mean() for n in names]
    e = [ev[n]['qe'].std() / np.sqrt(ev[n]['n']) for n in names]
    ax[0].errorbar(range(len(names)), y, e, fmt='o')
    ax[0].set_xticks(range(len(names)))
    ax[0].set_xticklabels(names, rotation=40, ha='right', fontsize=8)
    ax[0].set_ylabel('mean flash charge per channel, 0-3 us (fC, lower bound)')
    ax[0].axvline(6.5, color='k', lw=0.5)
    ax[0].text(7, max(y) * 0.95, 'HV ~5-10 V higher', fontsize=8)
    for n in ('none (58+59)', '3He/Al (62)', 'Pb (63)', 'Au (64)', 'Al+C (69+72)'):
        ax[1].hist(ev[n]['qe'], bins=np.linspace(0, 700, 71), histtype='step', density=True, label=n)
    ax[1].set_xlabel('per-event mean charge per channel (fC, lower bound)')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(io.out_dir('targets'), 'targets.png'), dpi=120)


if __name__ == '__main__':
    main()
