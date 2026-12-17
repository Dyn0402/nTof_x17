"""synthesis.py -- sheet resistance of the resistive paste: every estimate we have, per chamber, against the probe on the boards.

rho_s = K / D, K = 13.9e-4 mm2/ns at 1 MOhm/sq (response solver, production insulator, W1 kernels at nx 3120 with the strips as
built, 486 on 780 um, deposit on a strip: k_486.py, 2026-12-17; it was 14.2e-4 with the 550/800 um strips of the products). Estimates of D along the strips (1e-4 mm2/ns), all from existing fits:
  pass 1 : rc_D_y of the pass-1 calibration, Y view, pinned t0 (docs/PARAMETERS.md). Chamber E carries the H4 beam value, 2.2.
  joint  : head-on pulse stacks, X and Y together, X fixes the drift diffusion (cloud_basics FINDINGS 28, bench_pinrc_profile_*.json).
  shape  : charge of the 3rd Y neighbour of near-vertical M3 tracks, read with the forward model of chamber A (d_map.py inputs). The model
           column has chamber A's gas and length, so this one is a cross-check for the other chambers.
The three share data on the bench but not the method; chamber E also has the beam. Probe: rhos_compare.json (bulk-lab notebook).
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; K, KERR = 13.9, .08
SW = os.path.join(os.environ.get('WORK_DATA', os.path.expanduser('~/x17_local')), 'nTof_x17/paper1_gap_sharing')
P1 = dict(A=3.8, B=5.1, C=4.6, D=6.8, E=2.2); DET = dict(A=3, B=2, C=6, D=7, E=4)
J = {c: json.load(open(REPO / f'sps_beam_test_26/analysis/cloud_basics/results/bench_pinrc_profile_det{n}.json'))['free']['Drc'] * 1e4 for c, n in DET.items()}
m = json.load(open(REPO / 'rerun/paper1_gap/sharing/results/model_shape.json'))['y']; x = np.log([3.81875 * float(k) for k in m]); f3 = [v[2] for v in m.values()]
S = {}
for c in DET:
    d = pd.read_parquet(f'{SW}/shapes_{c}.parquet'); d = d[(d.view == 'y') & ~d.sat & (d.tan.abs() < .04)]
    S[c] = float(np.exp(np.interp(d.f3.median(), f3, x)))
pr = json.load(open(HERE.parent / 'stephan_bulklab_notes_2026-12-08/rhos_compare.json')); out = {}
print('chamber   D: pass1 joint shape   rho_s: pass1 joint shape   mean +- spread of the methods')
for c in DET:
    r = np.array([K / P1[c], K / J[c], K / S[c]]); out[c] = dict(D=[P1[c], J[c], S[c]], rho=r.tolist(), mean=float(r.mean()), sd=float(r.std(ddof=1)))
    print(f"{c}         {P1[c]:5.1f} {J[c]:5.1f} {S[c]:5.1f}          {r[0]:5.1f} {r[1]:5.1f} {r[2]:5.1f}          {r.mean():.1f} +- {r.std(ddof=1):.1f}")
R = np.array([out[c]['rho'] for c in DET]); mn = R.mean(0); ch = R.mean(1)
meth = R.std(1, ddof=1); real = np.sqrt(max(ch.var(ddof=1) - (meth ** 2).mean() / 3, 0))
sem = np.hypot(ch.std(ddof=1) / np.sqrt(5), KERR * ch.mean())
out['fleet'] = dict(mean_per_method=mn.tolist(), mean=float(ch.mean()), err=float(sem), chamber_rms=float(ch.std(ddof=1)), chamber_rms_without_method=float(real), without_E=float(ch[:4].mean()))
out['probe'] = dict(mean=pr['probe_mean'], boards={k: [v['mean'], v['sd']] for k, v in pr['probe'].items()})
print(f"mean of the five chambers, per method: {np.round(mn,1)}; all: {ch.mean():.1f} +- {sem:.1f} (chamber rms {ch.std(ddof=1):.1f}, {real:.1f} without the method scatter); A-D only {ch[:4].mean():.1f}")
d = pr['probe_mean'][0] - ch.mean(); e = np.hypot(sem, pr['probe_mean'][1]); print(f"probe, sanded boards: {pr['probe_mean'][0]:.1f} +- {pr['probe_mean'][1]:.1f}; difference {d:+.1f} +- {e:.1f} ({abs(d)/e:.1f} sigma)")
# a probe that misses strips reads too high: fraction of the 51 strips that would have to be in contact
print(f"strips in contact that would make the two equal: {51*ch.mean()/pr['probe_mean'][0]:.0f} of 51")
w = 1 / np.array([sem, pr['probe_mean'][1]]) ** 2; v = np.array([ch.mean(), pr['probe_mean'][0]]); out['combined'] = [float((w * v).sum() / w.sum()), float(w.sum() ** -.5)]
print('combined: %.1f +- %.1f MOhm/sq; drain time of a strip %.0f ms' % (*out['combined'], 1e3 * .4115 ** 2 / np.pi ** 2 * out['combined'][0] * 1e6 * .6437e-6))
json.dump(out, open(HERE / 'synthesis.json', 'w'), indent=1)

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 11}); fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160, constrained_layout=True); BL, OR, G = '#257de0', '#f47230', '#52514e'
bd = [('PCB 4', 'PCB 4 (sanded)'), ('PCB 6', 'PCB 6 (sanded)'), ('PCB 2', 'PCB 2 (sanded)')]; y = 0; tk = []
for k, l in bd: a, s = out['probe']['boards'][k]; ax.errorbar(a, y, xerr=s, fmt='o', color=BL, ms=8, lw=2); tk.append((y, l)); y += 1
y += .6; a, s = out['probe']['mean']; ax.axvspan(a - s, a + s, ymin=0, ymax=1, color=BL, alpha=.10, lw=0)
a, s = ch.mean(), sem; ax.axvspan(a - s, a + s, color=OR, alpha=.12, lw=0)
for c in DET:
    for v, mk, l in zip(out[c]['rho'], 'osD', ('pass 1 calibration (E: SPS beam)', 'X and Y pulse stacks', 'third neighbor of vertical tracks')):
        ax.plot(v, y, mk, color=OR, mfc='white' if mk != 'o' else OR, ms=7.5, mew=1.7, label=l if c == 'A' else None, zorder=3)
    ax.plot([min(out[c]['rho']), max(out[c]['rho'])], [y, y], color=OR, lw=1.5, alpha=.6); tk.append((y, 'Chamber ' + c)); y += 1
ax.set(yticks=[t[0] for t in tk], yticklabels=[t[1] for t in tk], ylim=(y - .4, -.6), xlim=(0, 8.5), xlabel='Sheet resistance of the resistive strips (MΩ/□)'); ax.tick_params(axis='y', length=0)
ax.legend(frameon=False, fontsize=9, loc='upper right', title='from the charge spread', title_fontsize=9); ax.spines[['top', 'right', 'left']].set_visible(False); ax.grid(axis='x', color='#e1e0d9', lw=.8); ax.set_axisbelow(True)
fig.savefig(HERE / 'synthesis.png')
