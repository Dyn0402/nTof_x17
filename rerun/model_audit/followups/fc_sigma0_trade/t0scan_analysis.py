#!/usr/bin/env python3
"""t0scan_analysis.py --dir DIR -- sigma0 on the SPS head-on planes under different t0 treatments, from the per-plane
chi2(t0, sigma0, Dp, D) grids of fc_headon_t0scan.py (2026-12-17).

Treatments (each gives per-plane chi2 grids over (sigma0, Dp, D), fed to analyse_fc_headon.analyse, same models):
  lm        the LM reference fit's p0, w, t0 (the fitter since 2026-10-28)
  nm        the Nelder-Mead reference fit's p0, w, t0 (the October fitter)
  profile   t0 profiled: the minimum over the scanned t0 values (lead - 300 ... lead + 40 ns by default) per plane and grid point
  prof_ge<D> t0 profiled over delta >= D only (how far an early t0 matters)
  d<D>      t0 fixed at lead + D
Bench (bench_pinned/ subdirectory, bench_pinned_sigma0.py): sigma0 at the pinned trigger latency per chamber and view.
Also: where the per-plane minimum lies (delta at the best grid point), how many planes sit at the scan edge, and the
chi2 cost of the lm / nm t0 relative to the profile.  Writes results/fc_headon_t0scan.json.
"""
import argparse, glob, json, os, pickle
import numpy as np
from analyse_fc_headon import analyse

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = [('raw700', 243), ('raw450', 156), ('raw275', 96)]
FIXED = [-300, -200, -140, -100, -60, -40, -20, 0, 20, 40]
WINDOWS = [-200, -100, -60]


def load(d, fld, v):
    rows = []; meta = None
    for f in sorted(glob.glob(os.path.join(d, f'sps_{fld}_{v}_c*.pkl'))):
        D = pickle.load(open(f, 'rb')); rows += D['rows']; meta = D
    rows = [r for r in rows if np.isfinite(r['G']).all() and np.isfinite(r.get('G_lm', 0)).all() and np.isfinite(r.get('G_nm', 0)).all()]
    rows.sort(key=lambda r: r['eid'])
    return rows, meta


def pick(rows, meta, idx):
    """per-plane (s0, dp, dv) grids at the delta index idx[i] of each plane."""
    return np.stack([r['G'][j] for r, j in zip(rows, idx)]).astype(float)


def nearest(meta, dl):
    D = np.asarray(meta['DELTAS'])
    return np.abs(np.asarray(dl, float)[:, None] - D[None, :]).argmin(1)


def treat(rows, meta):
    D = np.asarray(meta['DELTAS'])
    G = np.stack([r['G'] for r in rows]).astype(float)                 # (n, delta, s0, dp, dv)
    out = {}
    lead = np.array([r['lead'] for r in rows])
    nm_ok = np.array([r['ref']['nm'] is not None for r in rows])
    if 'G_lm' in rows[0]:                       # the grid at each fitter's own (p0, w, t0)
        out['lm'] = np.stack([r['G_lm'] for r in rows]).astype(float)
        out['nm'] = np.stack([r['G_nm'] for r in rows]).astype(float)
    else:                                       # --full runs without them: nearest scanned t0 on the LM line
        out['lm'] = pick(rows, meta, nearest(meta, [r['ref']['lm']['t0'] - r['lead'] for r in rows]))
        out['nm'] = pick(rows, meta, nearest(meta, [(r['ref']['nm'] or r['ref']['lm'])['t0'] - r['lead'] for r in rows]))
    out['profile'] = G.min(1)
    for lo in WINDOWS:
        out[f'prof_ge{lo}'] = G[:, D >= lo].min(1)
    for d in FIXED:
        out[f'd{d}'] = G[:, int(np.argmin(abs(D - d)))]
    # where each plane's minimum sits (at its best grid point) and the cost of the fitters' t0
    best = G.reshape(len(G), len(D), -1)
    gi = best.min(1).argmin(1)
    dmin = D[best[np.arange(len(G)), :, gi].argmin(1)]
    stats = dict(n=len(G), nm_ok=int(nm_ok.sum()),
                 dmin_q=np.percentile(dmin, [10, 25, 50, 75, 90]).tolist(),
                 at_low_edge=float(np.mean(dmin <= D[0])), at_high_edge=float(np.mean(dmin >= D[-1])),
                 lm_minus_lead_q=np.percentile([r['ref']['lm']['t0'] - r['lead'] for r in rows], [10, 25, 50, 75, 90]).tolist(),
                 nm_minus_lead_q=np.percentile([(r['ref']['nm'] or r['ref']['lm'])['t0'] - r['lead'] for r in rows],
                                               [10, 25, 50, 75, 90]).tolist(),
                 lead_q=np.percentile(lead, [10, 50, 90]).tolist())
    # chi2 above the profile at the common best grid point of the profile, for the two fitters' t0
    P = out['profile'].sum(0); i = np.unravel_index(np.argmin(P), P.shape)
    for k in ('lm', 'nm'):
        dc = out[k][(slice(None),) + i] - out['profile'][(slice(None),) + i]
        stats[f'dchi_{k}_vs_profile_q'] = np.percentile(dc, [25, 50, 75, 90]).tolist()
        stats[f'dchi_{k}_vs_profile_sum'] = float(dc.sum())
    # chi2(delta) of the median plane at the profile's best grid point, relative to each plane's minimum
    c = G[(slice(None), slice(None)) + i]
    stats['median_dchi_vs_delta'] = dict(delta=D.tolist(), dchi=np.median(c - c.min(1, keepdims=True), 0).tolist())
    return out, stats


def _smin(S0, y):
    from scipy.interpolate import CubicSpline
    xf = np.linspace(S0[0], S0[-1], 2001); return float(xf[np.argmin(CubicSpline(S0, y)(xf))])


def bench(d, nboot=200):
    """bench_pinned_sigma0.py outputs: sigma0 per chamber and view at the pin (delta 0) with the bundle's Dp and with
    Dp free, one sigma0 for both views, the chi2-preferred common offset of t0 from the pin, and d sigma0 / d delta."""
    res = {}; rng = np.random.default_rng(5)
    for f in sorted(glob.glob(os.path.join(d, 'bench_det*.pkl'))):
        B = pickle.load(open(f, 'rb')); det = os.path.basename(f)[6:-4]
        S0, DP, DL = np.asarray(B['S0']), np.asarray(B['DP']), np.asarray(B['DELTAS'])
        j0 = int(np.argmin(abs(DP - B['dp_bundle']))); m0 = int(np.argmin(abs(DL)))
        G = {v: np.stack([r['G'] for r in B['rows'][v] if np.isfinite(r['G']).all()]).astype(float) for v in 'xy'}
        out = dict(n_x=len(G['x']), n_y=len(G['y']), dp_bundle=B['dp_bundle'])
        for v in 'xy':
            Gv = G[v]; T = Gv.sum(0)
            out[f's0_{v}_pin_dpb'] = _smin(S0, T[m0, :, j0])
            out[f'err_{v}_pin_dpb'] = float(np.std([_smin(S0, Gv[rng.integers(0, len(Gv), len(Gv))][:, m0, :, j0].sum(0)) for _ in range(nboot)]))
            i, j = np.unravel_index(np.argmin(T[m0]), T[m0].shape)
            out[f's0_{v}_pin_dpfree'] = _smin(S0, T[m0, :, j]); out[f'dp_{v}_pin_free'] = float(DP[j])
            out[f's0_{v}_vs_delta_dpb'] = {int(dl): _smin(S0, T[m, :, j0]) for m, dl in enumerate(DL)}
            m, i, j = np.unravel_index(np.argmin(T), T.shape)
            out[f'best_delta_{v}'] = float(DL[m]); out[f'best_dp_{v}'] = float(DP[j]); out[f's0_{v}_best'] = _smin(S0, T[m, :, j])
            out[f't0_free_minus_pin_q_{v}'] = np.percentile([r['t0_free'] - r['pin'] for r in B['rows'][v]], [10, 25, 50, 75, 90]).tolist()
        Tc = G['x'].sum(0)[m0, :, j0] + G['y'].sum(0)[m0, :, j0]
        out['s0_common_pin_dpb'] = _smin(S0, Tc)
        bs = []
        for _ in range(nboot):
            bx = rng.integers(0, len(G['x']), len(G['x'])); by = rng.integers(0, len(G['y']), len(G['y']))
            bs.append(_smin(S0, G['x'][bx][:, m0, :, j0].sum(0) + G['y'][by][:, m0, :, j0].sum(0)))
        out['err_common_pin_dpb'] = float(np.std(bs))
        sl = np.polyfit(DL, [out['s0_x_vs_delta_dpb'][int(x)] + out['s0_y_vs_delta_dpb'][int(x)] for x in DL], 1)[0] / 2
        out['ds0_per_10ns'] = float(10 * sl)
        res[det] = out
        print(f'   bench {det}: n {out["n_x"]}/{out["n_y"]}; at the pin, bundle Dp {B["dp_bundle"]}: sigma0 X {out["s0_x_pin_dpb"]:.3f}+-{out["err_x_pin_dpb"]:.3f} '
              f'Y {out["s0_y_pin_dpb"]:.3f}+-{out["err_y_pin_dpb"]:.3f}, common {out["s0_common_pin_dpb"]:.3f}+-{out["err_common_pin_dpb"]:.3f}; '
              f'Dp free X {out["s0_x_pin_dpfree"]:.3f} (Dp {out["dp_x_pin_free"]}) Y {out["s0_y_pin_dpfree"]:.3f} (Dp {out["dp_y_pin_free"]}); '
              f'chi2-preferred offset X {out["best_delta_x"]:+.0f} Y {out["best_delta_y"]:+.0f} ns; d sigma0 / 10 ns {out["ds0_per_10ns"]:+.4f} mm')
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dir', required=True); ap.add_argument('--nboot', type=int, default=200)
    a = ap.parse_args()
    res = {}
    if os.path.isdir(os.path.join(a.dir, 'bench_pinned')):
        res['bench_pinned'] = bench(os.path.join(a.dir, 'bench_pinned'), a.nboot)
    for fld, E in FIELDS:
        rx, mx = load(a.dir, fld, 'x'); ry, my = load(a.dir, fld, 'y')
        if not rx or not ry:
            continue
        Tx, Sx = treat(rx, mx); Ty, Sy = treat(ry, my)
        meta = dict(S0=np.asarray(mx['S0']), DP=np.asarray(mx['DP']), DV=np.asarray(mx['DV']))
        res[fld] = dict(field_V_cm=E, stats=dict(x=Sx, y=Sy), treatments={})
        print(f'== {fld} ({E} V/cm): X {len(rx)} planes, Y {len(ry)}')
        for v, S in (('x', Sx), ('y', Sy)):
            print(f'   {v}: per-plane minimum at delta q10..q90 {np.round(S["dmin_q"])}, at low edge {S["at_low_edge"]:.2f}; '
                  f'LM t0-lead {np.round(S["lm_minus_lead_q"])}, NM {np.round(S["nm_minus_lead_q"])}; '
                  f'chi2 above profile LM median {S["dchi_lm_vs_profile_q"][1]:.0f} sum {S["dchi_lm_vs_profile_sum"]:.0f}, '
                  f'NM median {S["dchi_nm_vs_profile_q"][1]:.0f} sum {S["dchi_nm_vs_profile_sum"]:.0f}')
        for name in Tx:
            D = dict(meta, x=dict(G=Tx[name], dof=np.array([r['ref']['lm']['dof'] for r in rx])),
                     y=dict(G=Ty[name], dof=np.array([r['ref']['lm']['dof'] for r in ry])))
            r = analyse(D, a.nboot); r.pop('prof', None)
            M, Er = r['models'], r['boot_err']
            res[fld]['treatments'][name] = r
            print(f'   {name:10s} prod_c {M["prod_c"]["s0"]:.3f}  c_all {M["c_all"]["s0"]:.3f}±{Er["c_all_s0"]:.3f} '
                  f'(Dp {M["c_all"]["dp"]:.4f} D {M["c_all"]["d"]:.1e})  free X {M["free"]["s0_x"]:.3f} Y {M["free"]["s0_y"]:.3f}  '
                  f'Dp X/Y {M["free"]["dp_x"]:.4f}/{M["free"]["dp_y"]:.4f}  sum chi2 {M["free"]["chi"]:.0f}')
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    json.dump(res, open(os.path.join(HERE, 'results', 'fc_headon_t0scan.json'), 'w'), indent=1,
              default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))


if __name__ == '__main__':
    main()
