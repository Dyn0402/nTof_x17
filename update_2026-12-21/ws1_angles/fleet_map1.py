#!/usr/bin/env python3
"""fleet_map1.py -- the Paper II fleet figure (fig:fleet) with the waveform arm on the per-mounting map angles (WS1 step 2).

This is rerun/paper1_floor/hits_arm.py with one change: the waveform arm W takes the angle of the 11-24 per-mounting maps
(map1, the five-time-block cross-validated value; rerun/calib/phimap/map1/angles_cv.py row_angles 'cv'), joined to the floor
frames by event id. Everything else is hits_arm.py's own code (H0 table, FD convention, re-alignment, efficiency), imported,
not copied. With FLEET_ANGLES=pass1 the script reproduces results/fleet.json of 2026-10-31 bit for bit.

  sample    03_angles' interior_good sample of the calibration rows (the frames), W fit ok and an H0 fit in the view.
            map1: events with no cross-validated map angle (D X only) are dropped from both arms, as Paper I drops them; railed tracks of chambers D and E are left out of BOTH arms, as Paper I leaves them out of its numbers
            (decision 11-24). The all-events variant is in the json as well.
  angle     both arms in FD's convention (global d(tan_ref) line and the cross-validated 2D 40 mm tilt map removed, s68 over
            |d| <= 5 deg), as in the figure of 10-31. The json also holds W's plain s68 (map angle, no further removal, no clip).
  position, efficiency  unchanged by the map (the map changes only the angle); recomputed on the same code.

    WORK_DATA=/media/ucla/work .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/fleet_map1.py
Inputs: $WORK_DATA/paper2_update/ws1/{hits,rays,frames} (fetch_inputs.py), map1 tables under $PHIMAP_JOB (angles_cv.py).
Writes results/fleet_map1.json and figures/fleet_map1.{pdf,png} here.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
W = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws1')
os.environ.setdefault('FLOOR_HITS', os.path.join(W, 'hits'))
os.environ.setdefault('FLOOR_RAYS', os.path.join(W, 'rays'))
os.environ.setdefault('FLOOR_FRAMES', os.path.join(W, 'frames'))
sys.path[:0] = [os.path.join(REPO, 'rerun', 'paper1_floor'), os.path.join(REPO, 'rerun', 'calib', 'phimap', 'map1'),
                os.path.join(REPO, 'papers')]
import floorlib as C  # noqa: E402
import hits_arm as HA  # noqa: E402
import angles_cv as AC  # noqa: E402

MODE = os.environ.get('FLEET_ANGLES', 'map1')


def plain_s68(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(np.percentile(np.abs(d - np.median(d)), 68))


def load_map1(key, exclude_railed=True):
    """the frame with d_map [deg] = atan(map1 cv tan) - atan(tan_ref); railed D/E tracks dropped (both arms)."""
    F = C.load(key)
    A = AC.row_angles(key)
    parts = []
    for p in 'xy':
        g = F[F.view == p].copy()
        j = A.reindex(g.event_id.values)
        same = (np.abs(j[f'{p}_p1'].values - g.tan_theta.values) < 1e-6)
        assert same.all(), (key, p, (~same).sum())
        g['d_map'] = np.degrees(np.arctan(j[f'{p}_cv'].values) - np.arctan(g.tan_ref.values))
        g['map_used'] = j[f'{p}_used'].values
        g['excl'] = j[f'{p}_excl'].values
        if exclude_railed:
            g = g[~g.excl]
        # events whose cross-validated map angle is undefined (D X: the map is used but no fold covers the event) are
        # dropped from both arms, as angles_cv.restat drops them from Paper I's numbers
        g = g[np.isfinite(g.d_map)]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def run(exclude_railed=True):
    """hits_arm.one() on frames with d_map; W's FD numbers for arm d_map added next to d_vt/d_pass."""
    res = {}
    orig_load = C.load
    for det, key in C.CALIB.items():
        F = load_map1(key, exclude_railed) if MODE == 'map1' else orig_load(key)
        HA.C.load = lambda k, F=F: F      # hits_arm.one() calls C.load(key)
        try:
            r = HA.one(det, key)
        finally:
            HA.C.load = orig_load
        if MODE == 'map1':
            H = HA.hits_table(key)
            for p in 'xy':
                g = C.sample(F, p, arm='d_map')
                u = H[f'h{p}_u'].reindex(g.event_id).to_numpy()
                hp = H[f'h{p}_pos'].reindex(g.event_id).to_numpy()
                g = g[np.isfinite(u) & np.isfinite(hp)].reset_index(drop=True)
                assert len(g) == r['views'][p]['n_common'], (key, p)
                (ws, wse), (wt, wte) = HA.fd_s68(g.d_map.to_numpy(), g.tan_ref.to_numpy(), g.p0.to_numpy(),
                                                 g.o_p0.to_numpy(), g.event_id.to_numpy())
                r['views'][p]['W']['d_map'] = dict(s68_slope=ws, s68_slope_err=wse, s68=wt, s68_err=wte,
                                                   s68_plain_noclip=plain_s68(g.d_map), frac_map_used=float(g.map_used.mean()))
                r['views'][p]['W']['d_pass']['s68_plain_noclip'] = plain_s68(g.d_pass)
                r['views'][p]['W']['d_vt']['s68_plain_noclip'] = plain_s68(g.d_vt)
        res[det] = r
    return res


def figure(res, path, arm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import paper_style as ps
    ps.use()
    dets = [d for d in ps.DETS if d in res]          # public order A..E
    x = np.arange(len(dets))
    fig, ax = plt.subplots(1, 3, figsize=(ps.WIDTH['full'], 2.3), layout='constrained')
    hc = {'x': '0.45', 'y': '0.75'}
    wc = {'x': '#0b3d91', 'y': '#56B4E9'}
    for i, p in enumerate(('x', 'y')):
        off = -0.2 + 0.4 * i
        h = [res[d]['views'][p]['H0']['s68'] for d in dets]
        w = [res[d]['views'][p]['W'][arm]['s68'] for d in dets]
        ax[0].bar(x + off - 0.09, h, 0.18, color=hc[p], label=f'hits, {p.upper()}')
        ax[0].bar(x + off + 0.09, w, 0.18, color=wc[p], label=f'waveforms, {p.upper()}')
        h = [res[d]['views'][p]['pos_core_um']['H0'] for d in dets]
        w = [res[d]['views'][p]['pos_core_um']['W'] for d in dets]
        ax[1].bar(x + off - 0.09, h, 0.18, color=hc[p])
        ax[1].bar(x + off + 0.09, w, 0.18, color=wc[p])
    ax[0].set_ylabel(r'angle $s_{68}$ [°]')
    ax[1].set_ylabel(r'position core $\sigma$ [µm]')
    ax[2].bar(x - 0.13, [100 * res[d]['eff_5mm']['H0'] for d in dets], 0.26, color=hc['x'], label='hits')
    ax[2].bar(x + 0.13, [100 * res[d]['eff_5mm']['W'] for d in dets], 0.26, color=wc['x'], label='waveforms')
    ax[2].set_ylabel('efficiency within 5 mm [%]')
    ax[2].set_ylim(0, 100)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='outside upper center', ncol=4, frameon=False, fontsize=7)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels([ps.NAME[d] for d in dets])
        a.set_xlabel('chamber')
        a.grid(axis='y', alpha=0.3)
        a.grid(axis='x', visible=False)
    ps.panel_labels(ax)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.replace('.pdf', '.png'), dpi=200)


def main():
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    if MODE != 'map1':
        res = run()
        json.dump(res, open(os.path.join(HERE, 'results', 'fleet_pass1_repro.json'), 'w'), indent=1, default=float)
        return
    res = run(exclude_railed=True)
    res_all = run(exclude_railed=False)
    out = dict(definition='hits_arm.py on the calibration rows (frames 2026-10-31), W = map1 cv angle (d_map), FD convention '
                          '(slope + cross-validated 2D 40 mm tilt removed, s68 over |d|<=5 deg) for both arms; railed D/E '
                          'tracks left out of both arms; d_vt/d_pass = the 10-31 arms on the same events',
               inputs=dict(frames=os.environ['FLOOR_FRAMES'], hits=os.environ['FLOOR_HITS'], rays=os.environ['FLOOR_RAYS'],
                           map1=AC.MAP1, map1_final=AC.FINAL),
               rows=C.CALIB, excl_railed=res, all_events={d: {p: dict(n_common=v['views'][p]['n_common'],
                                                                         W_map=v['views'][p]['W']['d_map'],
                                                                         H0=v['views'][p]['H0'])
                                                                  for p in 'xy'} for d, v in res_all.items()})
    json.dump(out, open(os.path.join(HERE, 'results', 'fleet_map1.json'), 'w'), indent=1, default=float)
    figure(res, os.path.join(HERE, 'figures', 'fleet_map1.pdf'), 'd_map')
    import paper_style as ps
    for d in ps.DETS:
        r = res[d]
        print(ps.NAME[d], {p: dict(n=v['n_common'], H0=round(v['H0']['s68'], 3), W_vt=round(v['W']['d_vt']['s68'], 3),
                                   W_map=round(v['W']['d_map']['s68'], 3),
                                   W_map_plain=round(v['W']['d_map']['s68_plain_noclip'], 3),
                                   pos=(round(v['pos_core_um']['H0']), round(v['pos_core_um']['W'])))
                           for p, v in r['views'].items()},
              {k: round(100 * v, 1) for k, v in r['eff_5mm'].items() if v is not None})


if __name__ == '__main__':
    main()
