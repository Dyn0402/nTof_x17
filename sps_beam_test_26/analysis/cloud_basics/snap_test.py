#!/usr/bin/env python3
"""snap_test.py -- does X charge snap to the resistive-strip grid?

Geometry (checked 2026-12-16).  The readout is a checkerboard of 512 x 512 pads, 0.68 mm on a 0.78 mm pitch. X strip n
joins the X pads of pad column n, Y strip m joins the Y pads of pad row m. In the cache coordinate (the strip map) a
strip sits at 0.78 mm x its geometric index exactly (pos / 0.78 = 64 (ch // 64) + 63 - ch % 64 for every channel, both
views), so x = 0.78 n is the centre of readout strip n AND of pad column n.  The resistive strips run along y, 486 um wide
on the 780 um pad pitch, with the gaps over the pad centres (docs/detector_spec/microscope_2026-12-15/FINDINGS.md 3, 10).
Their centres therefore lie on the boundaries between pad columns, at x = 0.78 n + 0.39, and they modulate only the X
coordinate. Y is the reference for the readout's own non-linearity (DNL).

Phase convention: theta = 2 pi x / 0.78 mm.  First harmonic Z1 = mean exp(i theta): phase 0 = pile-up on the readout
strip (= pad) centres, which is where the estimator's DNL puts it; phase +-180 deg = pile-up on the pad-column
boundaries, which is where snapping to a nominally placed resistive strip puts it.  Second harmonic Z2 = mean
exp(2 i theta) (period 0.39 mm): phase 0 for a pile-up on either the pad centres or the boundaries, so Z2 does not
separate the two.

Near-head-on tracks (|tan| < TAN), charge centroid of the view's time-integrated strip charges in a window of 2h+1
strips around the peak strip (h = 2 is the original estimator; h = 1 and h = 3 bracket it).  The window truncation is
itself a DNL that grows with the cloud width, so the wide window (h = 3) is the one closest to the true charge centroid.

Also:
- X (and Y, as a control) in four bins of the reference position along x and along y.
- The registration map of rerun/paper1_gap/xasym_registration (joint fit; phi = phi0 + a U + b W, U, W = column and row in
  units of 100 mm from the board centre, phi = 2 pi u / 780 um, u = pad centre minus nearest strip centre). The strip
  centre is then at theta = -phi. Complex regression z = D + P exp(-i phi) + Q sin phi: D is fixed to the pad grid, P is a
  pile-up on the mapped strip centres (snapping: P real, > 0), Q a shift that follows sin phi (the +-1 asymmetry).
- The narrowest third of events by peak-strip fraction (h = 3). The cut favours clouds centred on a strip, so it is
  compared only with the same cut in snap_toy.py.
- Rayleigh periodogram over 0.70-0.90 mm (h = 2), kept from the original test.

    snap_test.py [det2=<big_cache.pkl> ...]      (default: the five bench caches below)
Output: results/snap_test.json
"""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
TAN = 0.05
PITCH = 0.78
PERIODS = np.linspace(0.70, 0.90, 801)
HALF = (1, 2, 3)                  # window half-widths: 3, 5, 7 strips
NBOOT = 400
A = '/media/dylan/data/x17/cosmic_bench/Analysis'
DEFAULT = {
    'det2': f'{A}/mx17_det2_det3_overnight_6-22-26/longer_run/mx17_2/wft/plane_ratio/big_cache_3000.pkl',
    'det3': f'{A}/mx17_det3_saturday_scan_6-27-26/long_run_resist_490V_drift_1000V/mx17_3/wft/plane_ratio/big_cache_3000.pkl',
    'det4': f'{A}/mx17_det4_day_6-24-26/long_run/mx17_4/wft/plane_ratio/big_cache_3000.pkl',
    'det6': f'{A}/mx17_det6_det7_overnight_6-26-26/long_run/mx17_6/wft/plane_ratio/big_cache_3000.pkl',
    'det7': f'{A}/mx17_det6_det7_overnight_6-26-26/long_run/mx17_7/wft/plane_ratio/big_cache_3000.pkl',
}
PUBLIC = {'det3': 'A', 'det2': 'B', 'det6': 'C', 'det7': 'D', 'det4': 'E'}
REG = os.path.join(REPO, 'rerun/paper1_gap/xasym_registration/results/one_phase.json')
rng = np.random.default_rng(17)


def centroids(ev, view):
    """per event: centroid for each window in HALF, peak-strip fraction of the 5-strip charge, reference position at the mesh (x, y)"""
    rows = []
    for e in ev.values():
        if view not in e or abs(e[f'tan_{view}']) > TAN:
            continue
        P = e[view]; pos = np.asarray(P['pos'], float); q = np.asarray(P['W'], float).sum(1)
        k = int(np.argmax(q))
        q5 = np.clip(q[max(k - 2, 0):k + 3], 0, None)
        cs = []
        for h in HALF:
            qq = np.clip(q[max(k - h, 0):k + h + 1], 0, None)
            cs.append((pos[max(k - h, 0):k + h + 1] * qq).sum() / qq.sum() if qq.sum() > 0 else np.nan)
        rows.append(cs + [q[k] / q5.sum() if q5.sum() > 0 else np.nan, e['ref_mesh_x'], e['ref_mesh_y']])
    a = np.array(rows, float)
    return a[np.isfinite(a[:, :len(HALF)]).all(1)]


def periodogram(x):
    ph = 2j * np.pi * x[None, :] / PERIODS[:, None]
    return np.abs(np.exp(ph).mean(1)) ** 2 * len(x)


def harmonic(x, m):
    """complex m-th harmonic at the 0.78 mm pitch, analytic errors on Re/Im, bootstrap errors on amplitude and phase"""
    z = np.exp(2j * np.pi * m * x / PITCH)
    Z = z.mean(); n = len(z)
    b = np.array([z[rng.integers(0, n, n)].mean() for _ in range(NBOOT)])
    dph = np.angle(b * np.conj(Z))
    return dict(re=float(Z.real), im=float(Z.imag), re_err=float(z.real.std() / n ** .5), im_err=float(z.imag.std() / n ** .5),
                amp=float(abs(Z)), amp_err=float(np.std(abs(b))), phase_deg=float(np.degrees(np.angle(Z))),
                phase_err_deg=float(np.degrees(np.std(dph))), R=float(n * abs(Z) ** 2), p_rayleigh=float(np.exp(-n * abs(Z) ** 2)),
                noise_amp=float(0.886 / n ** .5))


def binned(x, coord, nb=4):
    edges = np.quantile(coord, np.linspace(0, 1, nb + 1))
    out = []
    for i in range(nb):
        k = (coord >= edges[i]) & (coord <= edges[i + 1])
        z = np.exp(2j * np.pi * x[k] / PITCH); Z = z.mean(); n = int(k.sum())
        out.append(dict(lo=float(edges[i]), hi=float(edges[i + 1]), n=n, re=float(Z.real), im=float(Z.imag),
                        err=float(1 / (2 * n) ** .5), amp=float(abs(Z)), phase_deg=float(np.degrees(np.angle(Z)))))
    return out


def registration(det, x, rx, ry):
    """regress exp(i theta) on [1, exp(-i phi), sin phi], phi from the joint registration fit.

    z = D + P exp(-i phi) + Q sin phi.  D is fixed to the pad grid (the DNL).  P is a pile-up on the mapped strip centres
    (theta = -phi): snapping gives P real and positive.  Q is a shift of the whole distribution that follows sin phi, i.e.
    the X +-1 asymmetry a1 = B sin phi seen through the centroid: z = D (1 - i eps sin phi) gives Q = -i D eps, and
    eps > 0 is a shift toward the mapped strip.  The shift in um per unit sin phi is eps * 780 / (2 pi).
    """
    if not os.path.exists(REG):
        return None
    J = json.load(open(REG)).get(PUBLIC[det])
    if J is None:
        return None
    p0, a, b = J['joint']['phase']
    U, W = (rx / PITCH - 255.5) * .0078, (ry / PITCH - 255.5) * .0078
    phi = p0 + a * U + b * W
    z = np.exp(2j * np.pi * x / PITCH)
    X = np.c_[np.ones_like(phi), np.exp(-1j * phi), np.sin(phi)]
    c, *_ = np.linalg.lstsq(X, z, rcond=None)
    r = z - X @ c
    s2 = np.mean(np.abs(r) ** 2) / 2
    e = np.sqrt(s2 * np.diag(np.linalg.inv(X.conj().T @ X)).real)   # per real and imaginary component
    D, P, Q = c
    eps = (1j * Q / D).real
    # bootstrap of eps (D can be small)
    n = len(z); eb = []
    for _ in range(NBOOT // 2):
        k = rng.integers(0, n, n)
        cb = np.linalg.lstsq(X[k], z[k], rcond=None)[0]
        eb.append((1j * cb[2] / cb[0]).real)
    out = dict(map=dict(phi0=p0, a=a, b=b, phi_range_deg=[float(np.degrees(np.percentile(phi, 5))),
                                                         float(np.degrees(np.percentile(phi, 95)))]),
               shift_um_per_sinphi=float(eps * PITCH * 1e3 / (2 * np.pi)),
               shift_um_err=float(np.std(eb) * PITCH * 1e3 / (2 * np.pi)))
    for l, v, er in zip(('D_grid', 'P_pileup', 'Q_shift'), c, e):
        out[l] = dict(re=float(v.real), im=float(v.imag), err=float(er), amp=float(abs(v)), phase_deg=float(np.degrees(np.angle(v))))
    return out


def main():
    args = sys.argv[1:] or [f'{d}={p}' for d, p in DEFAULT.items()]
    res = {'periods': PERIODS.tolist(), 'pitch_mm': PITCH, 'tan_max': TAN, 'windows': [2 * h + 1 for h in HALF],
           'phase_convention': 'theta = 2 pi x / 0.78 mm, x = strip-map coordinate; 0 = readout strip / pad centre, '
                               '180 = pad boundary = nominal resistive-strip centre (X only)'}
    for arg in args:
        det, path = arg.split('=', 1)
        if not os.path.exists(path):
            print(f'{det}: cache missing: {path}'); continue
        ev = pickle.load(open(path, 'rb'))
        res[det] = {'public': PUBLIC.get(det), 'cache': path}
        for view in ('x', 'y'):
            a = centroids(ev, view)
            x5 = a[:, HALF.index(2)]
            R = periodogram(x5)
            i78 = np.argmin(abs(PERIODS - 0.78)); i80 = np.argmin(abs(PERIODS - 0.80)); ipk = int(np.argmax(R))
            d = dict(n=int(len(a)), R=R.tolist(), R078=float(R[i78]), R080=float(R[i80]),
                     peak_period=float(PERIODS[ipk]), peak_R=float(R[ipk]), harm={})
            for j, h in enumerate(HALF):
                d['harm'][f'w{2 * h + 1}'] = dict(Z1=harmonic(a[:, j], 1), Z2=harmonic(a[:, j], 2))
            for j, h in enumerate(HALF):
                if h > 1:
                    d[f'bins_along_x_w{2 * h + 1}'] = binned(a[:, j], a[:, -2])
                    d[f'bins_along_y_w{2 * h + 1}'] = binned(a[:, j], a[:, -1])
                if view == 'x':
                    d[f'registration_w{2 * h + 1}'] = registration(det, a[:, j], a[:, -2], a[:, -1])
            pf = a[:, len(HALF)]; top = pf >= np.nanquantile(pf, 2 / 3)
            d['narrow_third'] = dict(pf_cut=float(np.nanquantile(pf, 2 / 3)), n=int(top.sum()),
                                     w7_Z1=harmonic(a[top, HALF.index(3)], 1),
                                     note='selection-biased (favours clouds centred on a strip); compare with snap_toy.py w7_Z1_top3')
            if view == 'x':
                d['narrow_third']['registration_w7'] = registration(det, a[top, HALF.index(3)], a[top, -2], a[top, -1])
            res[det][view] = d
            msg = '  '.join(f"w{k[1:]} Z1 {v['Z1']['amp']:.3f}@{v['Z1']['phase_deg']:+4.0f} Z2 {v['Z2']['amp']:.3f}@{v['Z2']['phase_deg']:+4.0f}"
                            for k, v in d['harm'].items())
            print(f'{det}/{PUBLIC.get(det)} {view}: n={len(a):4d}  R(0.78) {R[i78]:5.1f}  {msg}')
            if view == 'x' and d.get('registration_w7'):
                g = d['registration_w7']; P = g['P_pileup']; g3 = d['registration_w3']
                print(f'    registration map: pile-up P (w7) {P["re"]:+.3f} {P["im"]:+.3f}i +- {P["err"]:.3f}, '
                      f'shift of the w3 DNL peak toward the strip {g3["shift_um_per_sinphi"]:+.0f} +- {g3["shift_um_err"]:.0f} um per unit sin phi')
    json.dump(res, open(os.path.join(HERE, 'results', 'snap_test.json'), 'w'))


if __name__ == '__main__':
    main()
