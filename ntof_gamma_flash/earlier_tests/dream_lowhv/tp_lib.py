"""tp_lib.py -- helpers for the time structure of the flash on DREAM (Feb/May 2026).

Not run directly.
- class_wave(): pickup-subtracted mean waveform of the dedicated pulses, averaged over live connectors
- single_kernel(): the average single-deposit response from late, isolated post-flash hits
- shaper_kernel(): the DREAM shaper model (MX17_Geant response/dream/shaper.py), 180 ns, 50 us CSA
- unfold(): non-negative, smoothness-regularised current on a 20 ns grid
- emg fit: current = exponentially modified Gaussian (rise sigma, decay tau) + Gaussian bump
"""
import os
import sys

import numpy as np
from scipy.optimize import least_squares, nnls
from scipy.special import erfc

import lh_io as io
import reduce as rd
import scan

sys.path.insert(0, os.path.expanduser('~/PycharmProjects/MX17_Geant'))
from response.dream.shaper import DreamShaper  # noqa: E402

DT = 20.0


def live_cons(camp, run, sub, feu):
    live = scan.live_mask(camp, run, sub, feu)
    return [k for k in range(8) if live.reshape(8, 64)[k].mean() > 0.6]


def class_wave(camp, run, sub, feu, cls='ded', cons=None):
    d = rd.load(camp, run, sub, feu)
    c = scan.classes(d['e10'])
    cons = cons if cons is not None else live_cons(camp, run, sub, feu)
    w = d['evwf_con'][c == cls][:, cons, :].mean(1)
    return w.mean(0), w.std(0, ddof=1) / np.sqrt(max(len(w), 2)), int(len(w)), cons


def net_wave(camp, run, subs, feu, pk, cls='ded'):
    """Mean over subs of (W - P), each normalised to its area over 0.4-4 us; also returns the
    un-normalised mean and the pickup/signal area ratio. pk = (camp, run, sub) of the pickup sub-run."""
    cons = live_cons(camp, run, subs[0], feu)
    P, Pe, nP, _ = class_wave(*pk, feu, cls, cons)
    out, raw, ratio = [], [], []
    for s in subs:
        W, We, n, _ = class_wave(camp, run, s, feu, cls, cons)
        C = W - P
        a = C[20:200].sum()
        out.append(C / a)
        raw.append(C)
        ratio.append(P[20:200].sum() / a)
    out = np.array(out)
    return out.mean(0), out.std(0, ddof=1) / np.sqrt(len(out)) if len(out) > 1 else np.zeros(out.shape[1]), \
        np.array(raw), np.array(ratio), cons


def single_kernel(camp, run, subs, feu, amin=200, amax=1500, s_min=200):
    """Average late isolated hit, peak-normalised, aligned on the 50 % rise crossing (linear
    interpolation), on a 20 ns grid from -300 to +880 ns relative to that crossing."""
    snips = []
    for s in subs:
        d = rd.load(camp, run, s, feu)
        if d is None or 'snip' not in d:
            continue
        sn = d['snip']
        a = d['hit_a'][d['snip_hit']]
        hs = d['hit_s'][d['snip_hit']]
        ok = (a > amin) & (a < amax) & (hs >= s_min)
        sn = sn[ok]
        pkv = sn[:, 15]
        pre = np.abs(sn[:, :8]).max(1)
        post = sn[:, 30:].max(1)
        iso = (pre < 0.12 * pkv) & (post < 0.35 * pkv) & (sn[:, 15:].min(1) > -0.4 * pkv)
        snips.append(sn[iso] / pkv[iso, None])
    if not snips:
        return None
    sn = np.concatenate(snips)
    grid = np.arange(-15, 45) * DT
    tg = np.arange(-300, 900, DT)
    al = []
    for w in sn:
        r = w[:16]
        j = np.flatnonzero((r[:-1] < 0.5) & (r[1:] >= 0.5))
        if not len(j):
            continue
        j = j[-1]
        tc = (j + (0.5 - r[j]) / (r[j + 1] - r[j]) - 15) * DT
        al.append(np.interp(tg, grid - tc, w))
    al = np.array(al)
    return tg, al.mean(0), al.std(0) / np.sqrt(len(al)), len(al)


_SH = DreamShaper(reg1=0xD023, reg1_hi=0x891F, reg6=0xFFFF, pzc_residual=0.0, dt_ns=1.0, t_max_ns=20000.0)


def shaper_kernel():
    """(t_ns at 1 ns, unit-peak impulse response)"""
    return _SH.t, _SH.h


def response_matrix(nt, j0, j1, kernel_t, kernel_y, t_ref_kernel=0.0, sub=20):
    """Columns: response (sampled every DT, nt samples) to a unit-area box current of width DT starting
    at grid sample j (j0 <= j < j1). kernel = impulse response sampled at kernel_t (ns), t=0 at the
    impulse time for the model; for the empirical kernel t_ref_kernel shifts its origin."""
    ts = np.arange(nt) * DT
    cols = []
    for j in range(j0, j1):
        acc = np.zeros(nt)
        for k in range(sub):
            t0 = j * DT + (k + 0.5) * DT / sub
            acc += np.interp(ts - t0 + t_ref_kernel, kernel_t, kernel_y, left=0.0, right=0.0)
        cols.append(acc / sub)
    return np.array(cols).T


def unfold(C, err, R, lam):
    """min |(R I - C)/err|^2 + lam |D2 I|^2, I >= 0."""
    n = R.shape[1]
    D = np.diff(np.eye(n), 2, axis=0)
    A = np.vstack([R / err[:, None], np.sqrt(lam) * D])
    b = np.concatenate([C / err, np.zeros(D.shape[0])])
    x, _ = nnls(A, b, maxiter=20 * n)
    chi2 = float((((R @ x) - C) / err) ** 2).sum() if False else float(np.sum((((R @ x) - C) / err) ** 2))
    return x, chi2


def emg(t, a, mu, sig, tau):
    lam = 1.0 / max(tau, 1e-3)
    z = (mu + lam * sig ** 2 - t) / (np.sqrt(2) * sig)
    return a * lam / 2 * np.exp(lam / 2 * (2 * mu + lam * sig ** 2 - 2 * t)) * erfc(z)


def current_stats(tg, I, t_lo, t_hi):
    """Cumulative fractions of the current between t_lo and t_hi: t10, t50, t90 and the 10-90 width."""
    m = (tg >= t_lo) & (tg < t_hi)
    c = np.cumsum(I[m])
    if c[-1] <= 0:
        return dict(t10=np.nan, t50=np.nan, t90=np.nan, w1090=np.nan)
    c = c / c[-1]
    tt = tg[m] + DT / 2
    f = lambda q: float(np.interp(q, c, tt))  # noqa: E731
    return dict(t10=f(0.1), t50=f(0.5), t90=f(0.9), w1090=f(0.9) - f(0.1))


def diff_wave(camp, run, sub_hi, sub_lo, feu, cls='ded', cons=None):
    """W(V_hi) - W(V_lo): the pickup (the same at both voltages) cancels; the signal shape is kept if it
    does not depend on the voltage. Returns (C, err, cons, area_hi_over_diff)."""
    cons = cons if cons is not None else live_cons(camp, run, sub_hi, feu)
    Wh, Weh, nh, _ = class_wave(camp, run, sub_hi, feu, cls, cons)
    Wl, Wel, nl, _ = class_wave(camp, run, sub_lo, feu, cls, cons)
    C = Wh - Wl
    return C, np.sqrt(Weh ** 2 + Wel ** 2), cons, Wh[20:200].sum() / C[20:200].sum()


def unfold_auto(C, err, R, lams=10.0 ** np.arange(-2, 9), dchi=1.0):
    """Unfold for a ladder of lam (scaled to the data term); keep the largest lam whose chi2/ndf is
    within dchi of the smallest one."""
    n = R.shape[1]
    scale = np.sum((R / err[:, None]) ** 2) / n
    res = []
    for lam in lams:
        x, chi = unfold(C, err, R, lam * scale * 1e-6)
        res.append((lam, x, chi / len(C)))
    cmin = min(r[2] for r in res)
    ok = [r for r in res if r[2] <= cmin + dchi]
    return max(ok, key=lambda r: r[0]), res


def forward_fit(C, err, R, tgrid, mask, p0):
    """Fit current = EMG(a, mu, sig, tau) + Gaussian bump (b, mu2, s2), evaluated per grid bin,
    folded with R. Returns params, errors, chi2/ndf."""
    def cur(p):
        a, mu, sig, tau, b, mu2, s2 = p
        return (emg(tgrid + DT / 2, a, mu, sig, tau) + b * np.exp(-0.5 * ((tgrid + DT / 2 - mu2) / s2) ** 2)) * DT

    def res(p):
        return ((R @ cur(p) - C) / err)[mask]
    lo = [0, 300, 5, 5, 0, 1200, 100]
    hi = [np.inf, 1500, 600, 3000, np.inf, 3500, 1500]
    best = None
    for tau0 in (50, 150, 400):
        q = list(p0)
        q[3] = tau0
        s = least_squares(res, q, bounds=(lo, hi), max_nfev=20000)
        if best is None or s.cost < best.cost:
            best = s
    J = best.jac
    ndf = max(mask.sum() - len(p0), 1)
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, 2 * best.cost / ndf)
        e = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        e = np.full(len(p0), np.nan)
    return best.x, e, 2 * best.cost / ndf, cur(best.x)
