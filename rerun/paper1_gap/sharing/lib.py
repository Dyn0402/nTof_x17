"""lib.py -- shared helpers of the sharing study (rerun/paper1_gap/sharing): paths, the near-vertical shape observables,
smooth maps and cell maps.  Import only.

Inputs (read-only): the pass-1 tables and waveform caches of the gap study ($GAP_WORK, see ../README.md), the S4 caches of
the other chambers (fetched by fetch_s4.py), the audit libraries in ../audit.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(HERE, '..', 'audit'), os.path.join(HERE, '..'), REPO]
import d_lib as DL          # noqa: E402  (rows of all chambers; sets GAP_WORK)
import track_test as TT     # noqa: E402

GAP_WORK = DL.WORK
WORK = os.environ.get('SHARING_WORK') or os.path.join(os.environ.get('WORK_DATA', os.path.expanduser('~/x17_local')),
                                                      'nTof_x17', 'paper1_gap_sharing')
RES = os.path.join(HERE, 'results')
FIG = os.path.join(HERE, 'figures')
NAMES = ['U', 'W', 'UU', 'UW', 'WW']
#: chamber -> (pass-1 rows, cache directories with headon.pkl / incl.pkl)
SRC = {
    'A': (['det3:sat', 'det3:p2'], [f'{GAP_WORK}/build_sat_det3/out/sat_det3', f'{GAP_WORK}/build_g_det3_wknd/out/g_det3_wknd']),
    'B': (['det2:longer', 'det2:long', 'det2:short'], [f'{WORK}/s4/det2']),
    'C': (['det6:long'], [f'{WORK}/s4/det6']),
    'D': (['det7:long', 'det7:longer', 'det7:short'], [f'{WORK}/s4/det7']),
    'E': (['det4:624'], [f'{WORK}/s4/det4']),
}
#: the 25 June mounting of chamber A (bottom slot, drift 500 V): cache built by mirror_row.py + build_cache.py
KEY625 = 'c26__mx17_det3_day_6-25-26__long_run__mx17_3'
if os.path.exists(f'{WORK}/build625/out/{KEY625}/headon.pkl'):
    SRC['A625'] = (['det3:d625'], [f'{WORK}/build625/out/{KEY625}'])
TAN_VERT = 0.06      # |tan| of a view below which a track counts as near-vertical in that view
SAT_ADC = 3400.0     # a view with any sample above this is left out (the centre strip would be clipped)
MARGIN = 30.0        # mm from the edge of the active area
BETA_SLOPE = -0.68 / 1.68   # d ln v / d ln T for a change of the gap at fixed voltage (Magboltz beta = 0.68)


def P(U, W):
    """quadratic basis in (U, W) = position in units of 100 mm from the chamber centre"""
    return np.c_[np.ones_like(U), U, W, U * U, U * W, W * W]


def rfit(A, y, base=None, nit=4, clip=3.5):
    """robust least squares (MAD clipping); returns coefficients and the kept mask"""
    k0 = np.isfinite(y) if base is None else (base & np.isfinite(y))
    k = k0.copy()
    for _ in range(nit):
        c = np.linalg.lstsq(A[k], y[k], rcond=None)[0]
        r = y - A @ c
        k = k0 & (np.abs(r) < clip * 1.4826 * np.median(np.abs(r[k])))
    return c, k


def shapes(dirs):
    """One row per near-vertical view of a track: the charge of the strip with the most charge (q0) and of its three
    neighbours on each side, summed over the samples.  f1, f2, f3 = charge of the +-1, +-2, +-3 neighbours over q0;
    aQ = (Q-1 - Q+1)/(Q-1 + Q+1), -1 being the neighbour at lower position."""
    rows = []
    for dd in dirs:
        run = os.path.basename(dd.rstrip('/'))
        for nm in ('headon', 'incl'):
            d = pickle.load(open(f'{dd}/{nm}.pkl', 'rb'))
            for eid, e in d.items():
                xm = e['ref_mesh_x'] + 14 * e['tan_x']
                ym = e['ref_mesh_y'] + 14 * e['tan_y']
                if not (MARGIN < xm < 400 - MARGIN and MARGIN < ym < 400 - MARGIN):
                    continue
                for v in 'xy':
                    if v not in e or abs(e[f'tan_{v}']) > TAN_VERT:
                        continue
                    Wv = np.asarray(e[v]['W'], float)
                    pos = np.asarray(e[v]['pos'], float)
                    if Wv.shape[0] < 7:
                        continue
                    o = np.argsort(pos)
                    Wv, pos = Wv[o], pos[o]
                    Q = Wv[:, 3:30].sum(1)
                    i = int(np.argmax(Q))
                    if i < 3 or i > len(pos) - 4 or np.abs(np.diff(pos[i - 3:i + 4]) - 0.78).max() > 0.02:
                        continue        # the seven strips must be contiguous
                    q = Q[i - 3:i + 4]
                    rows.append(dict(run=run, eid=eid, view=v, tan=e[f'tan_{v}'], U=(xm - 200) / 100, W=(ym - 200) / 100,
                                     sat=bool(Wv.max() > SAT_ADC), amp=Wv[i].max(),
                                     f1=(q[2] + q[4]) / q[3], f2=(q[1] + q[5]) / q[3], f3=(q[0] + q[6]) / q[3],
                                     aQ=(q[2] - q[4]) / (q[2] + q[4])))
    S = pd.DataFrame(rows)
    S['lnamp'] = np.log(S.amp.clip(lower=1))
    return S


def detrend(S, tilt=None, obs=('f1', 'f2', 'f3', 'aQ')):
    """remove, per view, the dependence of each observable on the slope of the track IMAGE and on the amplitude;
    adds <ob>c (corrected) and <ob>k (kept by the clipping).  Unsaturated views only.
    The image of a vertical track is inclined where the drift lines are tilted, and an inclined image puts more charge on
    the neighbours.  The fit describes this through its transverse rate, so it is not a mismatch of the sharing.  With
    tilt = {view: (a0, a5, v0)} (offset_map) the slope used is tan_ref + [a0 + a(U, W)] / v0; without it, tan_ref."""
    S = S[~S.sat].copy()
    S['timg'] = S.tan
    if tilt is not None:
        for v in 'xy':
            m = (S.view == v).values
            a0, a5, v0 = tilt[v]
            S.loc[m, 'timg'] = S.tan[m] + (a0 + P(S.U[m].values, S.W[m].values)[:, 1:] @ a5) / v0
    for v in 'xy':
        m = (S.view == v).values
        if m.sum() < 30:
            continue
        for ob in obs:
            X = np.c_[np.ones(m.sum()), S.timg[m], S.timg[m] ** 2, S.lnamp[m] - S.lnamp[m].mean()]
            y = S.loc[m, ob].values.astype(float)
            c, k = rfit(X, y, nit=3)
            S.loc[m, ob + 'c'] = y - X[:, 1:] @ c[1:]
            S.loc[m, ob + 'k'] = k
    return S


def load_shapes(ch):
    p = f'{WORK}/shapes_{ch}.parquet'
    if not os.path.exists(p):
        os.makedirs(WORK, exist_ok=True)
        shapes(SRC[ch][1]).to_parquet(p)
    return pd.read_parquet(p)


def load_table(ch):
    return pd.concat([DL.load(k).assign(row=i) for i, k in enumerate(SRC[ch][0])], ignore_index=True)


def quad_map(S, view, ob, idx=None):
    """smooth quadratic map of a detrended observable -> 6 coefficients (constant first)"""
    d = S[(S.view == view)]
    if idx is not None:
        d = d.iloc[idx(len(d))]
    return rfit(P(d.U.values, d.W.values), d[ob + 'c'].values.astype(float))[0]


def vel_map(T, p, idx=None):
    """smooth quadratic map of ln(angle-scale velocity) of view p, unbinned: w = a(U, W) + v0 [1 + s(U, W)] tan_ref,
    with one constant and one velocity per row.  -> s (5 coefficients, U W UU UW WW), mean v0"""
    d = T if idx is None else T.iloc[idx(len(T))]
    tr = d[f'tan_ref_{p}'].values
    w = d[f'{p}_w'].values * 1e3
    Pm = P(d.Uref.values, d.Wref.values)[:, 1:]
    R = np.stack([(d.row.values == i).astype(float) for i in sorted(T.row.unique())], 1)
    nr = R.shape[1]
    c, _ = rfit(np.hstack([R, Pm, R * tr[:, None], Pm * tr[:, None]]), w, np.abs(tr) <= 0.6)
    v0 = float(np.mean(c[nr + 5:2 * nr + 5]))
    return c[2 * nr + 5:] / v0, v0


def offset_map(T, p):
    """the offset of the same fit: w at tan_ref = 0 is a0 + a(U, W) (um/ns).  -> (a0 mean over rows, 5 coefficients, v0)"""
    tr = T[f'tan_ref_{p}'].values
    w = T[f'{p}_w'].values * 1e3
    Pm = P(T.Uref.values, T.Wref.values)[:, 1:]
    R = np.stack([(T.row.values == i).astype(float) for i in sorted(T.row.unique())], 1)
    nr = R.shape[1]
    c, _ = rfit(np.hstack([R, Pm, R * tr[:, None], Pm * tr[:, None]]), w, np.abs(tr) <= 0.6)
    return float(np.mean(c[:nr])), c[nr:nr + 5], float(np.mean(c[nr + 5:2 * nr + 5]))


def time_map(T, idx=None, view=None):
    """smooth quadratic map of ln(drift time): the charge-time quantile q_u90 (mean of the views unless one is named),
    with its dependence on the charge and on |tan| fitted at the same time.  -> 5 coefficients"""
    d = T if idx is None else T.iloc[idx(len(T))]
    if view is None:
        lq = 0.5 * (np.log(d.x_q_u90.values) + np.log(d.y_q_u90.values))
    else:
        lq = np.log(d[f'{view}_q_u90'].values)
    ls = np.log(0.5 * (d.x_q_sum.values + d.y_q_sum.values))
    ls = ls - np.nanmedian(ls)
    R = np.stack([(d.row.values == i).astype(float) for i in sorted(T.row.unique())], 1)
    A = np.c_[R, P(d.Uref.values, d.Wref.values)[:, 1:], ls, np.abs(d.tan_ref_x.values), np.abs(d.tan_ref_y.values)]
    nr = R.shape[1]
    return rfit(A, lq)[0][nr:nr + 5]


def cell_edges(n):
    return np.linspace(-1.7, 1.7, n + 1), np.linspace(-1.5, 1.5, n + 1)


def cell_vel(T, n, minn=120):
    """ln v of each view per cell (ladder fit per cell) -> dict vx, vy (n x n, NaN where fewer than minn tracks)"""
    eu, ew = cell_edges(n)
    i, j = np.searchsorted(eu, T.Uref.values) - 1, np.searchsorted(ew, T.Wref.values) - 1
    M = {k: np.full((n, n), np.nan) for k in ('vx', 'vy', 'T')}
    lq = 0.5 * (np.log(T.x_q_u90.values) + np.log(T.y_q_u90.values))
    for a in range(n):
        for b in range(n):
            m = (i == a) & (j == b)
            if m.sum() < minn:
                continue
            for p in 'xy':
                c = TT.robust_const(T[f'tan_ref_{p}'].values[m], T[f'{p}_w'].values[m] * 1e3, 0.0, 1.0)
                M['v' + p][a, b] = np.log(abs(c[1]))
            q = lq[m]
            M['T'][a, b] = np.median(q[np.isfinite(q)])
    return M


def cell_shape(S, view, ob, n, minn=30):
    eu, ew = cell_edges(n)
    d = S[S.view == view]
    i, j = np.searchsorted(eu, d.U.values) - 1, np.searchsorted(ew, d.W.values) - 1
    M = np.full((n, n), np.nan)
    k = d[ob + 'k'].values.astype(bool)
    y = d[ob + 'c'].values
    for a in range(n):
        for b in range(n):
            m = (i == a) & (j == b) & k
            if m.sum() >= minn:
                M[a, b] = y[m].mean()
    return M


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return np.nan, int(ok.sum())
    a = a[ok] - a[ok].mean()
    b = b[ok] - b[ok].mean()
    return float(a @ b / np.sqrt(a @ a * b @ b)), int(ok.sum())
