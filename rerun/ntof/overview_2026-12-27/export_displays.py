"""export_displays.py -- three late events with two tracks (x view), from the waveform files of holistic/close -> data/displays.png"""
import os, sys, numpy as np, pandas as pd
D = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic/close/'; O = os.path.dirname(os.path.abspath(__file__)) + '/data/displays.png'
sys.path.insert(0, D); import disp, matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 10.5}); PM = disp.posmaps(); f, ax = plt.subplots(1, 3, figsize=(11, 3.7))
for a, (s, j, l, p) in zip(ax, [('off', 0, 'Electron and X-ray (chamber A)', 0), ('in', 2, 'Two electrons (chamber A)', 0), ('in', 8, 'V-shaped pair (chamber A)', 1)]):
    Z = np.load(D + f'wf_{s}.npz'); r = pd.read_parquet(D + f'sel_{s}.parquet').iloc[j]; disp.draw(a, Z['W'][j][p], Z['noise'][j][p], PM[r.arm][p], r, 'xy'[p]); print(l, r.arm)
    a.set_title(l, fontsize=10.5, loc='left'); a.set_xlabel('xy'[p] + ' strip position [mm]'); a.tick_params(labelsize=9)
ax[0].set_ylabel('arrival time [ns]'); f.tight_layout(); f.savefig(O, dpi=110)
