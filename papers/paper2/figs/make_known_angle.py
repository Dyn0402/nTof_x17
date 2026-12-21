#!/usr/bin/env python3
"""make_known_angle.py -- fig:known_angle of Paper II sec. 7.1: the reconstructed |tan| of the inclined view of chamber E over the
stage tangent, for the 13 settings whose drift velocity comes from the duration of the charge column.

Input: rerun/paper1_spsfigs/results/known_angle.json (tan_known.py), the same rows and values as the older two-panel figure
rerun/paper1_spsfigs/make_figs.py:known_angle.  That figure also showed two sets of points without a valid velocity (the retired
registry velocity and the bench velocity); they are left out here.  The band is the +-6 % uncertainty of the angle scale
(update_2026-12-21/ws3_known_angle).  The points carry the convention of the first draft (bench k_w, gap 28.8 mm, bench Dp), pending D2.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
D = json.load(open(os.path.join(REPO, 'rerun', 'paper1_spsfigs', 'results', 'known_angle.json')))
TS = np.tan(np.radians(25.4))
EMIN = 190.0

rows = {k: r for k, r in D['rows'].items() if r['stage_deg'] == 25.4 and r.get('tan_y_column') is not None and r['field_Vcm'] >= EMIN}
grp = {'cf4': [k for k in rows if not k.startswith('run60')], 'mix': [k for k in rows if k.startswith('run60')]}
assert len(grp['cf4']) == 5 and len(grp['mix']) == 8, {g: v for g, v in grp.items()}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(5.6, 3.3))
ax.axhspan(0.94, 1.06, color='#e9e8e4', lw=0, zorder=0, label='±6 % uncertainty of the angle scale')
ax.axhline(1, color='#777777', lw=1, ls='--', zorder=1)
out = {}
for g, mk, c, lab in (('cf4', 'o', '#2a78d6', 'Ar/CF$_4$/iC$_4$H$_{10}$ 88/10/2 %'), ('mix', 's', '#c05a1c', 'during the change of gas')):
    E = np.array([rows[k]['field_Vcm'] for k in grp[g]])
    r = np.array([abs(rows[k]['tan_y_column']) for k in grp[g]]) / TS
    ax.plot(E, r, mk, color=c, ms=5.5, mfc=c if g == 'cf4' else 'white', label=lab, zorder=3)
    out[g] = dict(mean=float(r.mean()), rms=float(r.std(ddof=1)), n=len(r))
allr = np.array([abs(r['tan_y_column']) for r in rows.values()]) / TS
out['all'] = dict(mean=float(allr.mean()), rms=float(allr.std(ddof=1)), n=len(allr), tan_min=float(allr.min() * TS), tan_max=float(allr.max() * TS))
ax.set_xlabel('drift field [V/cm]')
ax.set_ylabel(r'reconstructed $|\tan\theta|$ / tan 25.4°')
ax.set_ylim(0.85, 1.15)
ax.legend(fontsize=8, frameon=False, loc='upper left')
os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
fig.savefig(os.path.join(HERE, 'out', 'known_angle.pdf'), bbox_inches='tight')
fig.savefig(os.environ.get('CLAUDE_JOB_DIR', '/tmp') + '/tmp/known_angle.png', dpi=130, bbox_inches='tight') if os.environ.get('CLAUDE_JOB_DIR') else None
json.dump(out, open(os.path.join(HERE, 'out', 'known_angle.json'), 'w'), indent=1)
print(out)
