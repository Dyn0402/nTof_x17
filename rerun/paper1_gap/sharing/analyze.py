#!/usr/bin/env python3
"""analyze.py -- the sharing study: does the charge sharing between neighbouring strips, which varies across a board, explain
the view-dependent part of the angle-scale velocity map (Paper I Sec. 5.1: d ln v / d ln T = -0.74 with the X strips)?

Steps (all numbers -> results/results.json, arrays for the figures -> $SHARING_WORK/arrays.pkl):
  1. shape observables of near-vertical tracks per chamber, smooth maps with bootstrap errors
  2. chamber A (golden mounting): smooth maps of ln v per view and of ln T; cell-level test against the shape maps
  3. the controlled re-fit: sensitivity of v to the model's sharing parameters, and where each change is preferred
  4. the audit's own estimator of d ln v / d ln T (../audit/b_03_parts2_5.py Part 2) with the sharing term removed
  5. one registration phase for the X sharing and the X neighbour asymmetry
  6. the other chambers: prediction from chamber A's sensitivities against their measured view difference
"""
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import lib as L
from lib import P, rfit, NAMES

warnings.filterwarnings('ignore')
os.makedirs(L.RES, exist_ok=True)
R, ARR = {}, {}
rng = np.random.default_rng(7)
NB = 40


def boot(n):
    return rng.integers(0, n, n)


def cz(c, e=None):
    return {k: (float(v) if e is None else [float(v), float(s)]) for k, v, s in zip(NAMES, c, c if e is None else e)}


# ---------------------------------------------------------------- 1, 2: chamber A
T = {ch: L.load_table(ch) for ch in L.SRC}
Sraw = {ch: L.load_shapes(ch) for ch in L.SRC}
TILT = {ch: {p: L.offset_map(T[ch], p) for p in 'xy'} for ch in L.SRC}
S = {ch: L.detrend(Sraw[ch], TILT[ch]) for ch in L.SRC}
S_plain = L.detrend(Sraw['A'])        # with the slope of the reference track only, for comparison
R['counts'] = {ch: dict(tracks=int(len(T[ch])), vertical_views=int(len(Sraw[ch])), unsaturated_x=int((S[ch].view == 'x').sum()),
                        unsaturated_y=int((S[ch].view == 'y').sum())) for ch in L.SRC}
SHAPE_OBS = (('x', 'f1'), ('x', 'aQ'), ('y', 'f1'), ('y', 'f2'), ('y', 'f3'))


def smooth_all(ch, idx=None):
    out = {}
    for v, ob in SHAPE_OBS:
        out[v + ob] = L.quad_map(S[ch], v, ob, idx)
    for p in 'xy':
        s, v0 = L.vel_map(T[ch], p, idx)
        out['v' + p] = np.r_[v0, s]
    out['T'] = np.r_[0.0, L.time_map(T[ch], idx)]
    out['Tx'] = np.r_[0.0, L.time_map(T[ch], idx, 'x')]
    out['Ty'] = np.r_[0.0, L.time_map(T[ch], idx, 'y')]
    return out


SM, SME = {}, {}
for ch in L.SRC:
    SM[ch] = smooth_all(ch)
    bs = [smooth_all(ch, boot) for _ in range(NB)]
    if ch == 'A':
        BS_A = bs
    SME[ch] = {k: np.std([b[k] for b in bs], axis=0) for k in SM[ch]}
    R.setdefault('smooth', {})[ch] = {k: dict(mean=float(SM[ch][k][0]), mean_err=float(SME[ch][k][0]), **cz(SM[ch][k][1:], SME[ch][k][1:]))
                                      for k in SM[ch]}
    print(ch, 'smooth maps done', flush=True)
ARR['smooth'], ARR['smooth_err'] = SM, SME
R['A_f1_plain_detrend'] = cz(L.quad_map(S_plain, 'x', 'f1')[1:])
R['A_tilt'] = {p: dict(a0_over_v=TILT['A'][p][0] / TILT['A'][p][2], **cz(TILT['A'][p][1] / TILT['A'][p][2])) for p in 'xy'}

# cell-level test on chamber A, per run and pooled
n = 5
cellres = {}
TA = T['A']
for lab, sel in (('run1', TA.row == 0), ('run2', TA.row == 1)):
    M = L.cell_vel(TA[sel], n)
    F = {v + ob: L.cell_shape(S['A'], v, ob, n) for v, ob in SHAPE_OBS}
    rx, ry, dv = M['vx'] - L.BETA_SLOPE * M['T'], M['vy'] - L.BETA_SLOPE * M['T'], M['vx'] - M['vy']
    c = {}
    for nm, tgt in (('r_x', rx), ('r_y', ry), ('vx-vy', dv)):
        for k in F:
            ok = np.isfinite(tgt) & np.isfinite(F[k])
            x = F[k][ok] - F[k][ok].mean()
            c[f'{nm}|{k}'] = dict(r=L.corr(tgt, F[k])[0], slope=float(x @ (tgt[ok] - tgt[ok].mean()) / (x @ x)), cells=int(ok.sum()))
    ok = np.isfinite(dv) & np.isfinite(F['xf1']) & np.isfinite(F['yf3'])
    A = np.c_[np.ones(ok.sum()), F['xf1'][ok], F['yf3'][ok]]
    co = np.linalg.lstsq(A, dv[ok], rcond=None)[0]
    c['two_term'] = dict(xf1=float(co[1]), yf3=float(co[2]), explained=float(1 - (dv[ok] - A @ co).var() / dv[ok].var()), cells=int(ok.sum()))
    c['rms'] = {k: float(np.nanstd(v)) for k, v in (('vx', M['vx']), ('vy', M['vy']), ('T', M['T']), ('r_x', rx), ('r_y', ry), ('vx-vy', dv))}
    cellres[lab] = c
    ARR['cells_' + lab] = dict(M, r_x=rx, r_y=ry, dv=dv, **F)
M1, M2 = ARR['cells_run1'], ARR['cells_run2']
cellres['run1_vs_run2'] = {k: L.corr(M1[k], M2[k])[0] for k in ('r_x', 'r_y', 'dv')}
R['cells_A'] = cellres

# ---------------------------------------------------------------- 3: the re-fit
RF = f'{L.WORK}/refit'
ms = json.load(open(f'{L.RES}/model_shape.json'))
tab = L.DL.load('det3:sat').set_index('event_id')
base = pd.read_parquet(f'{RF}/base/events.parquet').set_index('event_id')
ids = base.index.intersection(tab.index)
Tt, B = tab.loc[ids], base.loc[ids]
clo = {c: float(np.nanmax(np.abs(Tt[c].values - B[c].values))) for c in ('x_w', 'y_w', 'x_p0', 'y_p0')}
R['refit'] = dict(events=int(len(ids)), closure_max_abs_diff=clo, variants={})
MODEL = {'sx_hi': ('x', '0.345'), 'sx_lo': ('x', '0.255'), 'dy_hi': ('y', '1.3'), 'dy_lo': ('y', '0.7'), 'as_p': ('asym', '+0.13'), 'as_m': ('asym', '-0.13')}
BASEK = {'x': '0.300', 'y': '1.0', 'asym': '+0.00'}


def ladder(tr, w):
    c = L.TT.robust_const(tr, w, 0.0, 1.0)
    return c[0], c[1]


for v in ('sx_hi', 'sx_lo', 'dy_hi', 'dy_lo', 'as_p', 'as_m'):
    V = pd.read_parquet(f'{RF}/{v}/events.parquet').set_index('event_id').reindex(ids)
    out = {}
    for pl in 'xy':
        tr = Tt[f'tan_ref_{pl}'].values
        w0, w1 = B[f'{pl}_w'].values * 1e3, V[f'{pl}_w'].values * 1e3
        ok = np.isfinite(w0) & np.isfinite(w1) & V[f'{pl}_ok'].fillna(False).values.astype(bool) & (np.abs(tr) <= 0.6)
        (a0, v0), (a1, v1) = ladder(tr[ok], w0[ok]), ladder(tr[ok], w1[ok])
        bs = []
        for _ in range(200):
            i = boot(ok.sum())
            c0, c1 = ladder(tr[ok][i], w0[ok][i]), ladder(tr[ok][i], w1[ok][i])
            bs.append([c1[1] / c0[1] - 1, c1[0] - c0[0]])
        e = np.std(bs, axis=0)
        rel = ((V[f'{pl}_chi2'] - B[f'{pl}_chi2']) / B[f'{pl}_chi2']).values
        U = Tt.Uref.values
        g = np.polyfit(U[ok], rel[ok], 1)
        gb = [np.polyfit(U[ok][i], rel[ok][i], 1) for i in (boot(ok.sum()) for _ in range(200))]
        out[pl] = dict(n=int(ok.sum()), dlnv=[float(v1 / v0 - 1), float(e[0])], dw0=[float(a1 - a0), float(e[1])],
                       dchi2_mean=[float(np.mean(rel[ok])), float(np.std(rel[ok]) / np.sqrt(ok.sum()))],
                       dchi2_slope_U=[float(g[0]), float(np.std([b[0] for b in gb]))],
                       dchi2_at=[float(np.polyval(g, -1.5)), float(np.polyval(g, 0.0)), float(np.polyval(g, 1.5))])
        if pl == 'x':
            ARR[f'refit_{v}'] = dict(U=U[ok], rel=rel[ok])
    if v in MODEL:
        pl, key = MODEL[v]
        # f1, f2, f3, a_Q of the model: variant minus pass 1
        out['model_shape_change'] = [float(a - b) for a, b in zip(ms[pl][key], ms[pl][BASEK[pl]])]
    R['refit']['variants'][v] = out
rv = R['refit']['variants']
# sensitivity: change of ln v of the DATA fit per unit by which the real sharing exceeds the model's (sign: model wider = data narrower)
sx = [-rv[k]['x']['dlnv'][0] / rv[k]['model_shape_change'][0] for k in ('sx_hi', 'sx_lo')]
sx_e = [rv[k]['x']['dlnv'][1] / abs(rv[k]['model_shape_change'][0]) for k in ('sx_hi', 'sx_lo')]
sy2 = [-rv[k]['y']['dlnv'][0] / rv[k]['model_shape_change'][1] for k in ('dy_hi', 'dy_lo')]
sy3 = [-rv[k]['y']['dlnv'][0] / rv[k]['model_shape_change'][2] for k in ('dy_hi', 'dy_lo')]
SX, SY3, SY2 = float(np.mean(sx)), float(np.mean(sy3)), float(np.mean(sy2))
# the delayed copy on one neighbour changes f1 and a_Q of the model: the response to a_Q alone is what is left after the f1 part
sa = [(-rv[k]['x']['dlnv'][0] - SX * rv[k]['model_shape_change'][0]) / rv[k]['model_shape_change'][3] for k in ('as_p', 'as_m')]
SA = float(np.mean(sa))
R['sensitivity'] = dict(S_x_per_f1=[SX, float(max(np.hypot(*sx_e) / 2, abs(sx[0] - sx[1]) / 2))], S_x_each=sx,
                        S_y_per_f3=[SY3, float(abs(sy3[0] - sy3[1]) / 2)], S_y_per_f2=[SY2, float(abs(sy2[0] - sy2[1]) / 2)],
                        S_y_each_f3=sy3, S_y_each_f2=sy2, S_a_per_aQ=[SA, float(abs(sa[0] - sa[1]) / 2)], S_a_each=sa)
print('S_x', sx, 'S_y(f3)', sy3, 'S_y(f2)', sy2, 'S_a', sa, flush=True)

# ---------------------------------------------------------------- 2b: smooth coefficients of chamber A with the sharing term removed
A0, AE = SM['A'], SME['A']
pred_gap = L.BETA_SLOPE * A0['T'][1:]
R['A_coefficients'] = dict(
    T=cz(A0['T'][1:], AE['T'][1:]), vx=cz(A0['vx'][1:], AE['vx'][1:]), vy=cz(A0['vy'][1:], AE['vy'][1:]),
    gap_prediction=cz(pred_gap, abs(L.BETA_SLOPE) * AE['T'][1:]),
    vx_corrected=cz(A0['vx'][1:] - SX * A0['xf1'][1:], np.hypot(AE['vx'][1:], SX * AE['xf1'][1:])),
    vx_corrected2=cz(A0['vx'][1:] - SX * A0['xf1'][1:] - SA * A0['xaQ'][1:], np.sqrt(AE['vx'][1:] ** 2 + (SX * AE['xf1'][1:]) ** 2 + (SA * AE['xaQ'][1:]) ** 2)),
    a_term=cz(SA * A0['xaQ'][1:], abs(SA) * AE['xaQ'][1:]),
    vy_corrected_f3=cz(A0['vy'][1:] - SY3 * A0['yf3'][1:], np.hypot(AE['vy'][1:], SY3 * AE['yf3'][1:])),
    vy_corrected_f2=cz(A0['vy'][1:] - SY2 * A0['yf2'][1:], np.hypot(AE['vy'][1:], SY2 * AE['yf2'][1:])),
    x_term=cz(SX * A0['xf1'][1:], SX * AE['xf1'][1:]), y_term_f3=cz(SY3 * A0['yf3'][1:], SY3 * AE['yf3'][1:]))

# a second estimator of the smooth ratio, with no cells: the two quadratic maps evaluated over the interior and regressed
gu, gw = np.meshgrid(np.linspace(-1.7, 1.7, 35), np.linspace(-1.5, 1.5, 31), indexing='ij')
PG = P(gu.ravel(), gw.ravel())[:, 1:]


def usl(cv, cT):
    x, y = PG @ cT, PG @ cv
    x, y = x - x.mean(), y - y.mean()
    return float(x @ y / (x @ x))


def unbinned(b):
    return dict(x=usl(b['vx'][1:], b['T'][1:]), y=usl(b['vy'][1:], b['T'][1:]),
                x_corrected=usl(b['vx'][1:] - SX * b['xf1'][1:], b['T'][1:]), y_corrected=usl(b['vy'][1:] - SY3 * b['yf3'][1:], b['T'][1:]))


ub, ube = unbinned(A0), [unbinned(b) for b in BS_A]
R['slopes_unbinned'] = {k: [ub[k], float(np.std([e[k] for e in ube]))] for k in ub}
print('unbinned smooth slopes', R['slopes_unbinned'], flush=True)

# ---------------------------------------------------------------- 4: the audit's estimator with the sharing term removed
import b_lib as BL  # noqa: E402


def fields(nn, run, sx_, sy_, ykey, sa_=0.0):
    M = BL.MAPS[run][nn]
    UU, WW = BL.grid(nn)
    F = {}
    for k in ('T', 'vx', 'vy'):
        y, e = np.log(M[k]), M[k + '_err'] / M[k]
        if k == 'vx':
            y = y - sx_ * (P(UU.ravel(), WW.ravel()) @ A0['xf1']).reshape(nn, nn) - sa_ * (P(UU.ravel(), WW.ravel()) @ A0['xaQ']).reshape(nn, nn)
        if k == 'vy':
            y = y - sy_ * (P(UU.ravel(), WW.ravel()) @ A0[ykey]).reshape(nn, nn)
        fit, res, _ = BL.wfit(y, e, nn, 2)
        F[k] = dict(tot=y - np.nanmean(y), smooth=fit - np.nanmean(y), fine=res)
    F['vm'] = {pt: 0.5 * (F['vx'][pt] + F['vy'][pt]) for pt in ('tot', 'smooth', 'fine')}
    return F


R['slopes'] = {}
for nn in (4, 6, 8):
    for vv in ('vx', 'vy', 'vm'):
        for part in ('tot', 'smooth', 'fine'):
            o = {}
            for lab, (sx_, sy_, yk, sa_) in (('measured', (0.0, 0.0, 'yf3', 0.0)), ('corrected', (SX, SY3, 'yf3', 0.0)), ('corrected_f2', (SX, SY2, 'yf2', 0.0)),
                                             ('corrected2', (SX, SY3, 'yf3', SA))):
                F1, F2 = fields(nn, 'run1', sx_, sy_, yk, sa_), fields(nn, 'run2', sx_, sy_, yk, sa_)
                s = BL.boot_cells(lambda a, b, c, d: BL.iv_slope(a, b, c, d),
                                  [F1[vv][part].ravel(), F2[vv][part].ravel(), F1['T'][part].ravel(), F2['T'][part].ravel()], nb=1500)
                o[lab] = [float(s[0]), float(s[1])]
            R['slopes'][f'{nn}|{vv}|{part}'] = o
print('slopes n=8 smooth:', {k: v for k, v in R['slopes'].items() if k.startswith('8|') and 'smooth' in k}, flush=True)

# ---------------------------------------------------------------- 5: one registration phase for f1 and a_Q of the X strips
def phase_fit(ch, nboot=60):
    """f1 = f0 + A cos(phi), a_Q = a0 + B sin(phi), phi = phi0 + a U + b W, fitted to the near-vertical X views of a chamber;
    chi2 (clipped at 3.5 sigma, as the fit) of a constant, two planes, two free quadratics and the one-phase model."""
    d = S[ch][(S[ch].view == 'x')]
    d = d[np.isfinite(d.f1c) & np.isfinite(d.aQc)]
    U, W, f, a = d.U.values, d.W.values, d.f1c.values, d.aQc.values
    s1 = 1.4826 * np.median(np.abs(f - np.median(f)))
    s2 = 1.4826 * np.median(np.abs(a - np.median(a)))

    def chi(rf, ra):
        return float(np.sum(np.clip(rf / s1, -3.5, 3.5) ** 2) + np.sum(np.clip(ra / s2, -3.5, 3.5) ** 2))

    def lin(cols, y):
        # the polynomial alternatives are fitted with the same loss as the phase model (residuals clipped at 3.5 sigma)
        sg = s1 if y is f else s2
        c0 = rfit(cols, y)[0]
        c = least_squares(lambda q: np.clip((y - cols @ q) / sg, -3.5, 3.5), c0).x
        return y - cols @ c

    def res(p, U=U, W=W, f=f, a=a):
        ph = p[3] + p[4] * U + p[5] * W
        return np.r_[np.clip((f - (p[0] + p[1] * np.cos(ph))) / s1, -3.5, 3.5), np.clip((a - (p[6] + p[2] * np.sin(ph))) / s2, -3.5, 3.5)]

    best = None
    for ph0 in (0.0, 0.8, 1.57, 2.4, 3.14, -0.8, -1.57, -2.4):
        for ka, kb in ((0.7, 0.0), (-0.7, 0.0), (0.0, 0.7), (0.0, -0.7), (1.4, 0.0), (0.0, 1.4)):
            r = least_squares(res, [f.mean(), 0.12, 0.12, ph0, ka, kb, np.median(a)])
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    pb = []
    for _ in range(nboot):
        i = boot(len(U))
        pb.append(least_squares(lambda q: res(q, U[i], W[i], f[i], a[i]), p).x)
    pe = np.std(pb, axis=0)
    Pq = P(U, W)
    k = float(np.hypot(p[4], p[5]))                      # rad per 100 mm along the direction of the phase
    out = dict(
        n=int(len(U)),
        chi2=dict(constant=chi(f - f.mean(), a - a.mean()), planes=chi(lin(Pq[:, :3], f), lin(Pq[:, :3], a)),
                  quadratics=chi(lin(Pq, f), lin(Pq, a)), one_phase=float(2 * best.cost)),
        npar=dict(constant=2, planes=6, quadratics=12, one_phase=7),
        par={kk: [float(v), float(e)] for kk, v, e in zip(('f0', 'A', 'B', 'phi0', 'a', 'b', 'a0'), p, pe)},
        period_mm=float(2 * np.pi / k * 100), period_err_mm=float(2 * np.pi / k * 100 * np.hypot(p[4] * pe[4], p[5] * pe[5]) / k ** 2),
        pitch_mismatch=float(0.78 / (2 * np.pi / abs(p[4]) * 100)) if abs(p[4]) > 1e-6 else 0.0,
        direction_deg=float(np.degrees(np.arctan2(p[5], p[4]))))
    return out, dict(p=p, U=U, W=W, f=f, a=a)


R['phase'], ARR['phase'] = phase_fit('A')
R['phase_other'] = {}
for ch in ('E', 'B'):
    R['phase_other'][ch], ARR['phase_' + ch] = phase_fit(ch, nboot=30)
print('phase A', R['phase']['par'], R['phase']['chi2'], flush=True)
for ch, o in R['phase_other'].items():
    print('phase', ch, {k: [round(x, 3) for x in v] for k, v in o['par'].items()}, {k: round(v) for k, v in o['chi2'].items()}, 'period', round(o['period_mm']), 'dir', round(o['direction_deg']), flush=True)

# ---------------------------------------------------------------- 6: the other chambers
R['other'] = {}
for ch in L.SRC:
    c, e = SM[ch], SME[ch]
    obs = c['vx'][1:] - c['vy'][1:]
    oe = np.hypot(e['vx'][1:], e['vy'][1:])
    pred = SX * c['xf1'][1:] - SY3 * c['yf3'][1:]
    pe_ = np.hypot(SX * e['xf1'][1:], SY3 * e['yf3'][1:])
    tot = np.hypot(oe, pe_)
    R['other'][ch] = dict(observed=cz(obs, oe), predicted=cz(pred, pe_), x_part=cz(SX * c['xf1'][1:], SX * e['xf1'][1:]),
                          chi2_no_effect=float(np.sum((obs / oe) ** 2)), chi2_prediction=float(np.sum(((obs - pred) / tot) ** 2)),
                          xf1=cz(c['xf1'][1:], e['xf1'][1:]), xaQ=cz(c['xaQ'][1:], e['xaQ'][1:]), xaQ_mean=[float(c['xaQ'][0]), float(e['xaQ'][0])],
                          xf1_mean=[float(c['xf1'][0]), float(e['xf1'][0])])
    print(ch, 'observed', np.round(100 * obs, 2), 'predicted', np.round(100 * pred, 2), 'chi2', round(R['other'][ch]['chi2_no_effect'], 1), '->',
          round(R['other'][ch]['chi2_prediction'], 1), flush=True)

json.dump(R, open(f'{L.RES}/results.json', 'w'), indent=1)
pickle.dump(ARR, open(f'{L.WORK}/arrays.pkl', 'wb'))
print('wrote', f'{L.RES}/results.json')
