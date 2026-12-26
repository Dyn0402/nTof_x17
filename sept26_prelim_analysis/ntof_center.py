# -*- coding: utf-8 -*-
"""ntof_center.py -- n_TOF hit times centred per arm, with ONE flash reference per bunch (Dylan 2026-12-26, PLAN_NEXT A2).

The slim's ``dt_ns`` (hit minus the predicted DREAM trigger time) has three offsets that the old flag window (|dt_ns| <= 25 ns
for every arm, ``candidate_filter.arm_flags``) ignored:

  1. the stored flash time of every channel jitters by 2-13 ns from bunch to bunch (``tof - tflash`` uses the channel's own
     tflash).  Removed with the jitter J(bunch, channel), measured from the hits themselves: tof - (t_pred + dt) is that
     channel's stored flash time.
  2. each channel has a constant latency, about -16 (A), +9 (B), +1 (C) and 0 ns (D) with the trigger of its own arm: G(channel).
  3. what is left is common to the bunch: BO(bunch).

``centre`` returns y = dt + J - G - BO: a hit of the arm that made the trigger sits at 0.  A particle in ANOTHER arm does not,
because G holds the trigger latency of its own arm.  ``trigger_flags`` therefore finds the arm that made the trigger (wall
group and plastic bar above 0.85 x the measured edge, within 6 ns) and puts the other arms on its clock:
z = y + g(arm) - g(trigger arm) - y(wall of the trigger arm).  wall_/plastic_/liq_/coinc_ are "any hit with |z| <= 25 ns"
(|y| when no trigger arm is found).  Hits of the +100 us control window (``is_control``) are not used; the old flags counted
them, which added 0.4 % (wall) and 1.5-2.2 % (plastic) of the triggers.

Not for beam-off runs: there the stored flash time is random.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = 'ABCD'
#: trigger edges [mV] used only to recognise the triggering arm (0.85 x edge): wall group sum, plastic bar
WALL_EDGE_MV = (26., 35., 38., 37.)
PLASTIC_EDGE_MV = (112., 136., 151., 130.)
EDGE_FRACTION = 0.85
LEG_DT_NS = 6.0
ACCEPT_NS = 25.0
#: arm latencies [ns] when a channel has too few large hits to measure its own
ARM_LATENCY_NS = (-16., 9., 1., 0.)
#: the hits whose tof is still good to 1 ns in float32
T_FLOAT32_NS = 16.7e6
CONTROL_SHIFT_NS = 1e5


def mv_factors(repo: Path | None = None) -> np.ndarray:
    """ADC to mV, [det 0-11, detn]."""
    repo = Path(repo) if repo else Path(__file__).resolve().parents[1]
    F = json.load(open(repo / 'mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']
    M = np.zeros((12, 9))
    for i, t in enumerate(['WALA', 'WALB', 'WALC', 'WALD', 'PSSA', 'PSSB', 'PSSC', 'PSSD']):
        for k, v in F[t].items():
            M[i, int(k)] = v
    return M


def centre(ev: pd.DataFrame, h: pd.DataFrame, mv_factors: np.ndarray):
    """ev: eventId (sorted, unique), bunch_key, t_pred_ns.  h: eventId, det, detn, dt_ns, amp, is_control, tof.
    Returns (dict of arrays for the kept hits: ix, det, dn, mv, y, control), info."""
    e = ev.eventId.to_numpy()
    ix = np.minimum(np.searchsorted(e, h.eventId.to_numpy()), len(e) - 1)
    ok = e[ix] == h.eventId.to_numpy()
    h, ix = h[ok], ix[ok]
    det, dn = h.det.to_numpy().astype(int), h.detn.to_numpy().astype(int)
    mv, dt = h.amp.to_numpy() * mv_factors[det, dn], h.dt_ns.to_numpy().astype(float)
    ctl = h.is_control.to_numpy() == 1
    bk = pd.factorize(ev.bunch_key)[0]
    nb, hb, ch = bk.max() + 1, bk[ix], det * 8 + dn - 1
    # 1. stored flash time of every (bunch, channel)
    tp = ev.t_pred_ns.to_numpy()[ix] + ctl * CONTROL_SHIFT_NS
    early = tp < T_FLOAT32_NS
    q = pd.DataFrame(dict(b=hb[early], c=ch[early], f=(h.tof.to_numpy().astype(float) - (tp + dt))[early])).groupby(['b', 'c']).f.median()
    TF = np.full((nb, 96), np.nan)
    TF[q.index.get_level_values(0), q.index.get_level_values(1)] = q.to_numpy()
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            med = np.nanmedian(TF, axis=0)
    J = np.nan_to_num(TF - med)
    y = dt + J[hb, ch]
    # 2. channel latency from the large hits (liquids: every hit, their signals are small)
    big = ~ctl & np.where(det < 4, mv > 15, np.where(det < 8, mv > 90, True))
    G = np.full(96, np.nan)
    for c in np.unique(ch):
        v = y[big & (ch == c)]
        v = v[np.abs(v) < 120]
        if len(v) < 50 or (c >= 64 and len(v) < 300):
            continue
        H, E = np.histogram(v, np.arange(-60, 61, 2))
        m = E[H.argmax()] + 1
        for _ in range(3):
            m = np.median(v[np.abs(v - m) < 25])
        G[c] = m
    g = np.array([np.nanmedian(G[a * 8:a * 8 + 8]) if np.isfinite(G[a * 8:a * 8 + 8]).any() else ARM_LATENCY_NS[a] for a in range(4)])
    arm_of = (np.arange(96) // 8) % 4
    fallback = ~np.isfinite(G)
    G = np.where(fallback, g[arm_of], G)
    y = y - G[ch]
    # 3. one offset per bunch
    s = big & (det < 8) & (np.abs(y) < 40)
    q = pd.DataFrame(dict(b=hb[s], x=y[s])).groupby('b').x.median()
    BO = np.zeros(nb)
    BO[q.index] = q.to_numpy()
    y = y - BO[hb]
    return dict(ix=ix, det=det, dn=dn, mv=mv, y=y, control=ctl), dict(arm_latency=g, G=G, jitter_sd=np.nanstd(TF - med, axis=0), n_fallback=int(fallback[np.unique(ch)].sum()))


def _largest(n, ix, sub, nsub, mv, t, pair):
    """Per event the largest of nsub channel (pair) amplitude sums, and its amplitude-weighted time."""
    k = ix * nsub + sub
    A, T = np.zeros(n * nsub), np.zeros(n * nsub)
    np.maximum.at(A, k, mv)
    o = np.argsort(mv, kind='stable')
    T[k[o]] = t[o]
    A, T = A.reshape(n, -1, pair), T.reshape(n, -1, pair)
    S = A.sum(2)
    j, r = S.argmax(1), np.arange(n)
    q = S[r, j]
    return q, np.where(q > 0, (A[r, j] * T[r, j]).sum(1) / np.maximum(q, 1e-9), np.nan)


def trigger_flags(ev: pd.DataFrame, h: pd.DataFrame, mv_factors: np.ndarray, accept_ns: float = ACCEPT_NS):
    """One row per event of ``ev``: trig_arm (0-3, -1 none), trig_<arm>, wall_/plastic_/liq_/coinc_<arm>, n_coinc_arms,
    n_wall_arms, wall_mv_<arm>, plastic_mv_<arm>.  Returns (table, info)."""
    c, info = centre(ev, h, mv_factors)
    n = len(ev)
    ix, det, dn, mv, y = (c[k] for k in ('ix', 'det', 'dn', 'mv', 'y'))
    use = ~c['control'] & (np.abs(y) < 20)
    out = {'eventId': ev.eventId.to_numpy()}
    W, P, TW, TP = [], [], [], []
    for a in range(4):
        m = use & (det == a)
        q, t = _largest(n, ix[m], dn[m] - 1, 8, mv[m], y[m], 2)
        W.append(q); TW.append(t)
        m = use & (det == 4 + a)
        q, t = _largest(n, ix[m], dn[m] - 1, 2, mv[m], y[m], 1)
        P.append(q); TP.append(t)
    W, P, TW, TP = (np.column_stack(v) for v in (W, P, TW, TP))
    with np.errstate(invalid='ignore'):
        M = (W > EDGE_FRACTION * np.array(WALL_EDGE_MV)) & (P > EDGE_FRACTION * np.array(PLASTIC_EDGE_MV)) & (np.abs(TP - TW) < LEG_DT_NS)
    tr = np.where(M.any(1), np.where(M, np.abs(TW), 99.).argmin(1), -1)
    r = np.arange(n)
    ga = info['arm_latency']
    ref = np.where(tr >= 0, ga[np.maximum(tr, 0)] + TW[r, np.maximum(tr, 0)], np.nan)
    z = np.where(tr[ix] >= 0, y + ga[det % 4] - ref[ix], y)
    near = ~c['control'] & (np.abs(z) <= accept_ns)
    out['trig_arm'] = tr.astype('int8')
    for i, a in enumerate(ARMS):
        out[f'trig_{a}'] = M[:, i]
        out[f'wall_mv_{a}'], out[f'plastic_mv_{a}'] = W[:, i].astype('f4'), P[:, i].astype('f4')
    for fam, b in (('wall', 0), ('plastic', 4), ('liq', 8)):
        for i, a in enumerate(ARMS):
            f = np.zeros(n, bool)
            f[ix[near & (det == b + i)]] = True
            out[f'{fam}_{a}'] = f
    for a in ARMS:
        out[f'coinc_{a}'] = out[f'wall_{a}'] & out[f'plastic_{a}']
    d = pd.DataFrame(out)
    d['n_coinc_arms'] = d[[f'coinc_{a}' for a in ARMS]].sum(axis=1).astype('int8')
    d['n_wall_arms'] = d[[f'wall_{a}' for a in ARMS]].sum(axis=1).astype('int8')
    return d, info
