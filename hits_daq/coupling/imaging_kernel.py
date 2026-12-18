#!/usr/bin/env python3
"""imaging_kernel.py KERNEL.npz [KERNEL.npz ...] --out imaging_kernel.json -- the imaging route with the resistive strips as built.

Question (coupling report, reopened 2026-12-16). The resistive strips are 486 um wide on the 780 um pad pitch with the gaps over the
pad centres. Every strip then lies over the boundary between two pad columns. Does charge on a strip image onto the neighbouring readout
channel in a way that explains part of the same-time sharing measured on chamber A (the prompt width sigma0 ~ 0.3 mm, or a nearest-neighbour
term k1 ~ 0.06-0.13 with a far-side floor of 0.07-0.09)?

Input: comb Green's functions solved by MX17_Geant scratchpad/2026-12-16/strip780/solve.py (W2 boundary, production insulator 53 um,
4 MOhm/sq, nx 3120 = 10 um). G_X[c, t, y, x] is the charge induced on X column c by a unit charge put on the resistive layer at (x, y) at
t = 0, relaxing on the strips afterwards; G_Y_even/odd[t, y, x] the same for a Y row centred at y = 0. A charge that lands in a gap stays.

Per view we build the response R(d, t) of one channel to a deposit at distance d from its centre (X: averaged over y across the 1.56 mm comb
period; Y: averaged over x), and by translation by whole pads the response of every other channel. Then, as response/digitizer does:
f_e of the charge follows G at once and f_ion = 1 - f_e follows it as a running mean over the ion transit T (a rectangle); the current is
shaped by CR-RC^2 with a 180 ns peaking time. Three ion arms: physics default (f_ion 0.908, T 340 ns), T14's working description (f_ion 0.2),
and no ions. Two gap arms: charge stays where it lands (funnel 0), or charge landing over a gap is moved to the nearer strip edge,
20 um inside (funnel 1, MX17_Geant digitize.py --gap-funnel). Extra Gaussian smear of the landing position (drift diffusion): 0.15 mm is the smear with which the analytic fit_kernel arms
(base, s033) reproduce their own first-four-sample stacks in results/coupling_summary.json, so it stands for the data's diffusion there.

Outputs per kernel / view / arm: near, far, far2 over centre (centre = the channel under the deposit), at the centre's shaped peak and at
fixed times, in the |phase| bins of the coupling report (0-0.2, 0.2-0.4, 0.4-0.5 pitch); the phase-averaged first-neighbour share
(W-1 + W+1)/W0; and the same-time kernels that describe the predicted footprint in the language of fit_kernel.py (a Gaussian box of width
sigma_eq; or sigma 0.033 with k1, k2).
Runs on lxplus (a kernel file is 1.27 GB and the X array alone 0.49 GB; do not load it on the desktop while other jobs run).
"""
import argparse
import json
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

P = 0.78                      # pad pitch [mm]
DT = 1.0                      # fine time step [ns]
TMAX = 3000.0
TP = 180.0                    # DREAM peaking time [ns], bench register 0x891F
ARMS = {'ions': (0.9077, 340.0), 'ions_feff02': (0.2, 340.0), 'no_ions': (0.0, 340.0)}
BINS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.5)]
TIMES = [60, 120, 180, 240, 300, 500, 1000]
FUNNEL_INSET = 0.020


def shaped(G, t_s, f_ion, transit):
    """G (n, nt) induced charge on the log time grid t_s [s] -> shaped signal on the 1 ns grid (n, nf)."""
    tf = np.arange(0.0, TMAX + DT, DT)
    tn = t_s * 1e9
    Q = np.array([np.interp(tf, tn, g) for g in G])
    L = int(round(transit / DT))
    c = np.cumsum(Q, axis=1)
    run = np.empty_like(c)
    run[:, :L] = c[:, :L] / L
    run[:, L:] = (c[:, L:] - c[:, :-L]) / L
    Qi = (1 - f_ion) * Q + f_ion * run
    I = np.diff(Qi, axis=1, prepend=0.0)
    tau = TP / 2
    h = (tf / tau) ** 2 * np.exp(2 - tf / tau)         # CR-RC^2, peak 1 at 2 tau: a charge step q peaks at q
    n = len(tf)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    S = np.fft.irfft(np.fft.rfft(I, nfft, axis=1) * np.fft.rfft(h, nfft)[None, :], nfft, axis=1)[:, :n]
    return tf, S


def smear(R, d, sig):
    """Gaussian smear of the landing position (R on the uniform d grid, axis 0)."""
    if sig <= 0:
        return R
    dd = d[1] - d[0]
    k = np.arange(-int(4 * sig / dd), int(4 * sig / dd) + 1) * dd
    w = np.exp(-0.5 * (k / sig) ** 2)
    w /= w.sum()
    out = np.zeros_like(R)
    for wi, ki in zip(w, np.round(k / dd).astype(int)):
        out += wi * np.roll(R, -ki, axis=0)
    return out


def funnel_map(d, strip_centre, width):
    """Position after funnelling: a landing in a gap moves to the nearer strip edge, FUNNEL_INSET inside."""
    s = d - strip_centre
    k = np.floor(s / P + 0.5)                           # floor, not round: translation by whole pads must commute with this
    r = s - k * P                                       # offset from the nearest strip centre
    half = width / 2
    gap = np.abs(r) > half
    rr = np.where(gap, np.sign(r) * (half - FUNNEL_INSET), r)
    return strip_centre + k * P + rr, gap


def analyse(R, d, tf, label):
    """R (nd, nf): response of the channel centred at d = 0. Fraction on channel k for a deposit at x: R(x - kP)."""
    dd = d[1] - d[0]
    ix = np.where(np.abs(d) <= P / 2 + 1e-9)[0]

    def at(x, k):
        j = np.round((x - k * P - d[0]) / dd).astype(int)
        return R[j]
    out = {'label': label}
    xs = d[ix]
    sg = np.where(xs >= 0, 1, -1)
    C0 = R[ix]                                           # centre channel, (n, nf)
    near = np.array([at(np.array([x]), s)[0] for x, s in zip(xs, sg)])
    far = np.array([at(np.array([x]), -s)[0] for x, s in zip(xs, sg)])
    far2 = np.array([at(np.array([x]), -2 * s)[0] for x, s in zip(xs, sg)])
    near2 = np.array([at(np.array([x]), 2 * s)[0] for x, s in zip(xs, sg)])
    ip = np.argmax(C0, axis=1)
    rows = np.arange(len(xs))
    pk = {n: (a[rows, ip] / C0[rows, ip]) for n, a in (('near', near), ('far', far), ('far2', far2), ('near2', near2))}
    ph = np.abs(xs) / P
    out['peak_time_ns'] = float(np.median(tf[ip]))
    out['bins_peak'] = {n: [float(np.mean(v[(ph >= a) & (ph < b + 1e-9)])) for a, b in BINS] for n, v in pk.items()}
    out['bins_t'] = {str(t): {n: [float(np.mean((a[:, int(t / DT)] / C0[:, int(t / DT)])[(ph >= lo) & (ph < hi + 1e-9)])) for lo, hi in BINS]
                              for n, a in (('near', near), ('far', far), ('far2', far2))} for t in TIMES}
    # phase-averaged first-neighbour share (W-1 + W+1)/W0 at the centre peak, uniform landing
    out['share1_peak'] = float(np.mean(pk['near'] + pk['far']))
    out['share2_peak'] = float(np.mean(pk['near2'] + pk['far2']))
    # profile on a fine phase grid, for the figure
    out['phase'] = (xs / P).tolist()
    out['near_peak'] = pk['near'].tolist()
    out['far_peak'] = pk['far'].tolist()
    out['far2_peak'] = pk['far2'].tolist()
    # same-time kernels in the language of fit_kernel.py: fraction on strip k = Gaussian(sigma) box over the pitch + k1, k2 copies
    Y = np.stack([near / C0, far / C0, near2 / C0, far2 / C0])[:, rows, ip]

    def model(s, k1=0.0, k2=0.0):
        z = 1 / (np.sqrt(2) * s)
        F = {k: 0.5 * (erf((k * P + P / 2 - np.abs(xs)) * z) - erf((k * P - P / 2 - np.abs(xs)) * z)) for k in range(-4, 5)}
        Fc = {k: F[k] + k1 * (F[k - 1] + F[k + 1]) + k2 * (F[k - 2] + F[k + 2]) for k in range(-2, 3)}
        return np.stack([Fc[1] / Fc[0], Fc[-1] / Fc[0], Fc[2] / Fc[0], Fc[-2] / Fc[0]])
    ok = np.isfinite(Y)
    Y = np.where(ok, Y, 0.0)
    f1 = least_squares(lambda p: ((model(p[0]) - Y) * ok).ravel(), [0.3], bounds=([0.01], [1.5]))
    f2 = least_squares(lambda p: ((model(0.033, p[0], p[1]) - Y) * ok).ravel(), [0.1, 0.01], bounds=([0, 0], [2, 1]))
    f3 = least_squares(lambda p: ((model(p[0], p[1], p[2]) - Y) * ok).ravel(), [0.25, 0.05, 0.01], bounds=([0.01, 0, 0], [1.5, 2, 1]))
    out['fit_gauss'] = dict(sigma=float(f1.x[0]), rms=float(np.sqrt(np.mean(f1.fun ** 2))))
    out['fit_s033'] = dict(k1=float(f2.x[0]), k2=float(f2.x[1]), rms=float(np.sqrt(np.mean(f2.fun ** 2))))
    out['fit_free'] = dict(sigma=float(f3.x[0]), k1=float(f3.x[1]), k2=float(f3.x[2]), rms=float(np.sqrt(np.mean(f3.fun ** 2))))
    return out


def reference_arms():
    """The data-fitted same-time kernels of fit_kernel.py (results/coupling_fits), no diffusion, as near/far in the same bins."""
    xs = np.linspace(-P / 2, P / 2, 157)
    ph = np.abs(xs) / P
    ref = {}
    for name, (s, k1, k2) in {'base_x': (0.3178, 0, 0), 'free_x': (0.2462, 0.0612, 0.0176), 's033_x': (0.033, 0.1312, 0.0100),
                              'base_y': (0.2756, 0, 0), 'free_y': (0.1166, 0.0923, 0.0212), 's033_y': (0.033, 0.1105, 0.0198)}.items():
        z = 1 / (np.sqrt(2) * s)
        F = {k: 0.5 * (erf((k * P + P / 2 - np.abs(xs)) * z) - erf((k * P - P / 2 - np.abs(xs)) * z)) for k in range(-4, 5)}
        Fc = {k: F[k] + k1 * (F[k - 1] + F[k + 1]) + k2 * (F[k - 2] + F[k + 2]) for k in range(-2, 3)}
        r = {'near': Fc[1] / Fc[0], 'far': Fc[-1] / Fc[0], 'far2': Fc[-2] / Fc[0], 'near2': Fc[2] / Fc[0]}
        ref[name] = {n: [float(np.mean(v[(ph >= a) & (ph < b + 1e-9)])) for a, b in BINS] for n, v in r.items() if n != 'near2'}
        ref[name]['share1'] = float(np.mean(r['near'] + r['far']))
        ref[name]['phase'] = (xs / P).tolist()
        ref[name]['near'] = r['near'].tolist()
        ref[name]['far'] = r['far'].tolist()
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kernels', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--smear', default='0,0.1,0.15,0.2', help='extra Gaussian landing smear(s) [mm]')
    a = ap.parse_args()
    smears = [float(s) for s in a.smear.split(',')]
    res = dict(reference=reference_arms(), kernels={}, settings=dict(tp_ns=TP, arms=ARMS, bins=BINS, funnel_inset_mm=FUNNEL_INSET,
                                                                     smears_mm=smears))
    for path in a.kernels:
        z = np.load(path)
        meta = json.loads(str(z['meta']))
        t = z['t']
        x = z['x'] * 1e3
        cols = z['x_cols'] * 1e3
        box = P * 40
        sc = meta['strip_centre_um'] * 1e-3
        w = meta['esl_width_um'] * 1e-3
        K = {'meta': meta, 'views': {}}
        print(os.path.basename(path), 'u', meta['offset_u_um'], 'strip centre', sc, flush=True)
        # --- X view: column 20, averaged over y (the comb period) ---
        GX = z['G_X']
        c0 = 20
        A = GX[c0].mean(axis=1).astype(np.float64)     # (nt, nx)
        yspread = (GX[c0].max(axis=1) - GX[c0].min(axis=1)).astype(np.float64)
        del GX
        d = (x - cols[c0] + box / 2) % box - box / 2
        o = np.argsort(d)
        d, A, yspread = d[o], A[:, o], yspread[:, o]
        keep = np.abs(d) <= 3.6 * P
        dX, AX = d[keep], A[:, keep].T                   # (nd, nt)
        K['views']['x'] = dict(y_variation_at_1us=float(np.max(yspread[np.argmin(np.abs(t - 1e-6))][keep])))
        sc_rel = (sc - cols[c0] + box / 2) % box - box / 2
        # --- Y view: even row, averaged over x ---
        GY = z['G_Y_even']
        AY = GY.mean(axis=2).astype(np.float64).T        # (ny, nt)
        del GY
        dY = z['y_Y'] * 1e3
        keepy = np.abs(dY) <= 3.6 * P
        dY, AY = dY[keepy], AY[keepy]
        fine = np.arange(-3.5 * P, 3.5 * P + 1e-9, 0.01)  # the Y grid is 97.5 um: interpolate to 10 um (the response is smooth in y)
        AY = np.array([np.interp(fine, dY, AY[:, i]) for i in range(AY.shape[1])]).T
        dY = fine
        for view, dv, Av in (('x', dX, AX), ('y', dY, AY)):
            for arm, (fi, T) in ARMS.items():
                tf, S = shaped(Av, t, fi, T)
                for fun in ((0, 1) if view == 'x' else (0,)):
                    Sv = S
                    if fun:
                        xm, gap = funnel_map(dv, sc_rel, w)
                        j = np.clip(np.round((xm - dv[0]) / (dv[1] - dv[0])).astype(int), 0, len(dv) - 1)
                        Sv = S[j]
                    for sg in smears:
                        key = f'{view}|{arm}|funnel{fun}|smear{sg:g}'
                        K['views'].setdefault(view, {})[key] = analyse(smear(Sv, dv, sg), dv, tf, key)
                        r = K['views'][view][key]
                        print(key, 'peak', round(r['peak_time_ns']), 'near', np.round(r['bins_peak']['near'], 3), 'far', np.round(r['bins_peak']['far'], 3),
                              'far2', np.round(r['bins_peak']['far2'], 3), 'share1', round(r['share1_peak'], 3),
                              'sig_eq', round(r['fit_gauss']['sigma'], 3), 'k1(s033)', round(r['fit_s033']['k1'], 3), 'free', {k: round(v, 3) for k, v in r['fit_free'].items()},
                              flush=True)
        # static (prompt, t = 0) and late images on the X column, no shaping: the plain capacitive picture
        r0 = sc_rel - P * np.round(sc_rel / P)          # the strip centre nearest to the column centre
        ix0 = np.argmin(np.abs(dX - r0))
        K['views']['x']['static'] = {
            'deposit_on_strip_centre_mm': float(dX[ix0]),
            'image_on_columns_t0': {str(k): float(np.interp(dX[ix0] - k * P, dX, AX[:, 0])) for k in range(-2, 3)},
            'image_on_columns_200ns': {str(k): float(np.interp(dX[ix0] - k * P, dX, AX[:, np.argmin(np.abs(t - 2e-7))])) for k in range(-2, 3)},
            'image_on_columns_1us': {str(k): float(np.interp(dX[ix0] - k * P, dX, AX[:, np.argmin(np.abs(t - 1e-6))])) for k in range(-2, 3)},
            'deposit_on_pad_centre': {str(k): float(np.interp(-k * P, dX, AX[:, np.argmin(np.abs(t - 2e-7))])) for k in range(-2, 3)}}
        print('static', json.dumps(K['views']['x']['static']), flush=True)
        res['kernels'][os.path.basename(path)] = K
    def rnd(o):
        if isinstance(o, float):
            return float(f'{o:.5g}')
        if isinstance(o, list):
            return [rnd(v) for v in o]
        if isinstance(o, dict):
            return {k: rnd(v) for k, v in o.items()}
        return o
    json.dump(rnd(res), open(a.out, 'w'), separators=(',', ':'))
    print('->', a.out)


if __name__ == '__main__':
    main()
