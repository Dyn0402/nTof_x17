#!/usr/bin/env python3
"""measured_terms.py [A B] -- the two measured terms of the update on the §5 budget's own sample (map arm, analyze_map1.py):

1. the pillar control (papers/paper2/audit_2026-12-21/new_physics/pillar_angle_ctrl.py, moved onto this sample):
   per event the predicted shadow T (detector_rnd/pillars hexlat.Shade: the chamber's fitted triangular lattice, hex_<CH>.json,
   4.49-4.50 mm; its effective radius dead_<CH>.json at 0.35 mm smear; T = mean over depth of P(an electron lands on a pillar)).
   The pillar excess = s68^2(all) - s68^2(lowest-shadow 30 %), taken inside bins of the track inclination (T grows with it) and
   averaged over the bins: the part of the variance that goes with being shadowed.  Bootstrap over events (200).
2. the sub-pitch dependence: s68 of the residual in six bins of the fitted mesh position within the strip pitch, (p0 / 0.78) mod 1
   (0 = strip centre, mm17_m1_map.csv), |tan_ref| < 0.15 (the audit's cut), and the same against the M3 reference position (the
   control: a reference 0.2-0.3 mm wide cannot resolve a 0.78 mm pitch).  chi2 of the six values against their weighted mean;
   the 'sub-pitch excess' = mean s68^2 - mean of the best two bins' s68^2.
Sample: the clean events (ladder step 'topo': unsaturated, amplitude 10-80 %, single and band-free) of the map arm, calibration
and headline rows of each chamber pooled.  Output: results/measured_terms.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_map1 as AM  # noqa: E402
REPO = AM.REPO
sys.path.insert(0, os.path.join(REPO, 'detector_rnd', 'pillars'))
from hexlat import Lat, Shade  # noqa: E402

C, A = AM.C, AM.A
CH = {'A': 'det3', 'B': 'det2'}
DP2 = {'det2': .025 ** 2 / .0393, 'det3': .023 ** 2 / .0358}     # Dp^2 / v [mm^2 per mm of drift] (remainder_phase.py)
PW = '/media/ucla/work/pillars/'
P = 0.78
rng = np.random.default_rng(11)


def s68(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a) & (np.abs(a) <= 5)]
    return float(np.percentile(np.abs(a - np.median(a)), 68)) if len(a) > 20 else np.nan


def clean_sample(det):
    """per view: the clean (topo) events of the map arm, both rows of the chamber, with both views' positions and tangents."""
    AM.ARM = 'map'
    C.load, C.sample = AM.load_map, AM.sample_map
    keys = [C.CALIB[det], C.HEADLINE[det]]
    out = {'x': [], 'y': []}
    for key in keys:
        F = C.load(key)
        G = {}
        for p in 'xy':
            g = A.derived(C.sample(F, p))
            m = dict(A.ladder(g))['topo']
            G[p] = g[m].copy()
            G[p]['key'] = key
        # both reference tangents per event (the inclination for the angle bins) from the other view's frame rows
        Fr = F[['event_id', 'view', 'tan_ref']]
        tx = Fr[Fr.view == 'x'].drop_duplicates('event_id').set_index('event_id').tan_ref
        ty = Fr[Fr.view == 'y'].drop_duplicates('event_id').set_index('event_id').tan_ref
        for p in 'xy':
            g = G[p]
            g['trx'], g['try'] = tx.reindex(g.event_id).to_numpy(), ty.reindex(g.event_id).to_numpy()
            # positions and fitted tangents in (x, y)
            if p == 'x':
                g['X'], g['Y'], g['TX'], g['TY'] = g.p0, g.o_p0, g.tan_theta, g.o_tan_theta
            else:
                g['X'], g['Y'], g['TX'], g['TY'] = g.o_p0, g.p0, g.o_tan_theta, g.tan_theta
            out[p].append(g)
    return {p: pd.concat(v, ignore_index=True) for p, v in out.items()}


def pillar(ch, det, g, tref=False):
    """tref: the shadow from the M3 reference tangents instead of the fitted ones (independent of the fit's angle error)."""
    R0 = json.load(open(f'{PW}dead_{ch}.json'))['R']['0.35'][0]
    sh = Shade(Lat(ch), R0, DP2[det], 28.5, .35)
    tx, ty = (g.trx, g['try']) if tref else (g.TX, g.TY)
    T = sh(g.X.to_numpy(), g.Y.to_numpy(), tx.to_numpy(), ty.to_numpy())
    ok = np.isfinite(T) & np.isfinite(g.trx.to_numpy()) & np.isfinite(g['try'].to_numpy())
    d = g.dt.to_numpy()[ok]
    T = T[ok]
    tv = np.hypot(g.trx.to_numpy()[ok], g['try'].to_numpy()[ok])
    ab = np.digitize(tv, [.05, .1, .15, .2, .3])

    def est(idx):
        num = den = 0.
        for b in np.unique(ab[idx]):
            s = idx[ab[idx] == b]
            s = s[np.abs(d[s]) <= 5]
            lo = s[T[s] <= np.quantile(T[s], .3)]
            if len(lo) < 30:
                continue
            num += len(s) * (s68(d[s]) ** 2 - s68(d[lo]) ** 2)
            den += len(s)
        return num / den
    idx = np.arange(len(d))
    e0 = est(idx)
    bs = [est(rng.choice(idx, len(idx))) for _ in range(200)]
    lo3, hi15 = T < 0.03, T > 0.15
    return dict(R_eff_mm=R0, diam_eff_mm=2 * R0, n=int(len(d)), mean_T=float(T.mean()), excess_deg2=float(e0),
                excess_err=float(np.std(bs)), s68_all=s68(d), s68_T_lt_003=s68(d[lo3]), s68_T_gt_015=s68(d[hi15]),
                frac_T_gt_015=float(hi15.mean()))


def subpitch(g, p, col, tcut=0.15):
    c = g[np.abs(g.tan_ref) < tcut]
    ph = ((c[col] / P) % 1).to_numpy()
    d = c.dt.to_numpy()
    e = np.linspace(0, 1, 7)
    s, eb, n = [], [], []
    for a, b in zip(e[:-1], e[1:]):
        u = d[(ph >= a) & (ph < b)]
        u = u[np.abs(u) <= 5]
        s.append(s68(u))
        eb.append(float(np.std([s68(rng.choice(u, len(u))) for _ in range(150)])))
        n.append(int(len(u)))
    s, eb = np.array(s), np.array(eb)
    w = 1 / eb ** 2
    m = (s * w).sum() / w.sum()
    chi = float((((s - m) / eb) ** 2).sum())
    s2 = s ** 2
    exc = float(s2.mean() - np.sort(s2)[:2].mean())
    return dict(n=int(len(c)), s68=s.tolist(), err=eb.tolist(), n_bin=n, chi2=chi, dof=5, s68sq_range=float(np.ptp(s2)),
                excess_over_best_third_deg2=exc)


def main():
    chs = sys.argv[1:] or ['A', 'B']
    out = {}
    for ch in chs:
        det = CH[ch]
        S = clean_sample(det)
        o = out[ch] = {}
        for p in 'xy':
            g = S[p]
            o[p] = dict(n_clean=int(len(g)), s68_clean=s68(g.dt), pillar=pillar(ch, det, g), pillar_tref=pillar(ch, det, g, True),
                        subpitch_fit=subpitch(g, p, 'p0'), subpitch_ref=subpitch(g, p, 'r_mesh_' + p))
            pl, sp = o[p]['pillar'], o[p]['subpitch_fit']
            print(f"{ch} {p.upper()}: clean n {len(g)} s68 {o[p]['s68_clean']:.3f} | pillar excess {pl['excess_deg2']:+.3f} ± "
                  f"{pl['excess_err']:.3f} deg2 (sqrt {np.sqrt(max(pl['excess_deg2'], 0)):.2f} deg), mean T {pl['mean_T']:.3f}, "
                  f"s68 T<.03 {pl['s68_T_lt_003']:.3f} T>.15 {pl['s68_T_gt_015']:.3f} [ref tans: {o[p]['pillar_tref']['excess_deg2']:+.3f} ± {o[p]['pillar_tref']['excess_err']:.3f}] | sub-pitch (fit p0) "
                  + ' '.join(f'{a:.2f}±{b:.2f}' for a, b in zip(sp['s68'], sp['err']))
                  + f" chi2 {sp['chi2']:.1f}/5 excess {sp['excess_over_best_third_deg2']:.3f} | (ref pos) chi2 "
                  f"{o[p]['subpitch_ref']['chi2']:.1f}/5 " + ' '.join(f'{a:.2f}' for a in o[p]['subpitch_ref']['s68']), flush=True)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, 'results', 'measured_terms.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
