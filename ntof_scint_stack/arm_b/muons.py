"""muons.py -- cosmic muons of the beam-off run_149 through the liquid of each arm, in three independent ways, for all four arms.

  own    the chamber in front measures position and angle (A, C, D only: chamber B's angle in this run has an error of 0.22)
  opp    the OPPOSITE chamber measures the line (D for B, B for nothing, A <-> C); nothing from the arm's own chamber is used
  wide   the arm's own chamber gives the position only; the angle is a weighted mean of the prior, the fired wall group and plastic
         bar, the position along the wall bars (time difference and amplitude ratio of the two ends) and a poor chamber angle.
         For B the chamber angle is the run_149 one (velocity 4.9 um/ns, error 0.22).  For A, C, D the good angle is replaced by
         one with the same added error, so they go through exactly what B goes through; `own` is then their truth.
  scint  no chamber: every beam-off trigger with one wall group (both ends) and one plastic bar with a minimum-ionising signal

The tag is the C4 one (common.tagged).  Tables go to $WORK_DATA/ntof_arm_b/.

    python -m ntof_scint_stack.arm_b.muons
"""
import json

import numpy as np
import pandas as pd

from ntof_calorimetry import landau as LD
from ntof_scint_stack import ana as SA
from ntof_scint_stack.arm_b.common import ARMS, GEOM, OPP, OUT, R5, WORK, cross, fired, offsets, tagged, to_arm
from ntof_scint_stack.extract import PLAS_THR, hit_columns

HC = hit_columns('on') + hit_columns('off')
K = ['subrun', 'event_id']
PRIOR = (0.55, 0.90)             # spread of the muon slopes du/dw, dv/dw behind an arm that triggered
TMAX = 1.2                       # chamber slopes above this do not follow the wall any more (resolution.py)
BTAN = (0.22, 0.22)              # spread of chamber B's slope about the B-D line in run_149 (resolution.csv)
VB = 4.9                         # um/ns, slope of x_w, y_w against the B-D line in run_149
RNG = np.random.default_rng(1)


def load():
    H = pd.read_parquet(OUT / 'cosmic_hits.parquet')
    c = K + ['arm', 'gated', 'x_quality_ok', 'y_quality_ok', 'x_local', 'y_local', 'tanx', 'tany', 'x_w', 'y_w'] + [f'{p}_{x}' for p in ('p0', 'd') for x in 'xyz']
    T = pd.concat([pd.read_parquet(f, columns=c) for f in sorted(R5.glob('tracks_run_149*.parquet'))], ignore_index=True)
    T = T.merge(H[H.arm == 'A'][K + ['eid', 'ntof_arm']], on=K)
    T['gated'] = T.gated.fillna(False).astype(bool)
    T['q'] = T.x_quality_ok.fillna(False).astype(bool) & T.y_quality_ok.fillna(False).astype(bool)
    T['u_mm'], T['v_mm'] = T.x_local + T.arm.map({a: GEOM[a]['u_mm'] for a in ARMS}).astype(float), T.y_local
    return {a: H[H.arm == a].set_index('eid')[HC + ['ntof_arm']] for a in ARMS}, T


def single(T, arm, col):
    t = T[(T.arm == arm) & T[col]]
    return t[~t.eid.duplicated(keep=False)].reset_index(drop=True)


# ---- position along the wall bars -----------------------------------------------------------------------------------------------
def rob(x, y):
    k = np.isfinite(x) & np.isfinite(y)
    for _ in range(15):
        a, b = np.polyfit(x[k], y[k], 1)
        r = y - a * x - b
        s = 1.4826 * np.median(np.abs(r[k]))
        k = np.isfinite(r) & (np.abs(r) < 3 * s)
    return a, b, s


def ends(h, k):
    a, b = f'w{2 * k + 1}', f'w{2 * k + 2}'
    return (h[a + '_dt_on'] - h[b + '_dt_on']).to_numpy(float), np.log(h[a + '_amp_on'] / h[b + '_amp_on']).to_numpy(float)


def wall_calib(HA, T):
    """Per arm and wall group: slope and width of dt and ln(amplitude ratio) against v.  Slopes from late beam tracks (B: classes I, II).
    The time zero is not the same with and without beam, so the offset of dt comes from the cosmics: median of dt - slope v at the
    chamber's own v (the mean muon slope is zero there)."""
    d = pd.read_parquet(OUT / 'beam_all.parquet')
    d['arm'] = d.arm.astype(str)
    out = {}
    for a in ARMS:
        t = d[(d.arm == a) & (d.ms > 27) & ((a != 'B') | d.b_quality.astype('string').isin(['I', 'II']))].reset_index(drop=True)
        P = fired(cross(t.u_mm, t.v_mm, t.tu, t.tv, a), t[HC])
        c = single(T, a, 'q')
        c = c[c.y_local.abs() < 170]
        h = HA[a].loc[c.eid]
        for k in range(4):
            m = ((P.grp == k) & P.wboth_on & (P.d_edge_w > 10) & (P.v_w.abs() < 200)).to_numpy()
            dt, la = ends(t[m], k)
            v = P.v_w[m].to_numpy()
            s1, s2 = rob(v, dt), rob(v, la)
            dtc, _ = ends(h, k)
            r = dtc - s1[0] * c.v_mm.to_numpy()
            r = r[np.isfinite(r)]
            off = np.median(r)
            out[a, k] = dict(s_dt=s1[0], o_dt=off, sig_dt=0.8, s_la=s2[0], o_la=s2[1], sig_la=max(s2[2], 0.10))
    return out


def wall_v(h, grp, cal, arm):
    """(v at the wall, its error) from the two ends of the given group."""
    v, e = np.full(len(h), np.nan), np.full(len(h), np.nan)
    for k in range(4):
        m = grp == k
        c = cal[arm, k]
        dt, la = ends(h[m], k)
        v1, v2 = (dt - c['o_dt']) / c['s_dt'], (la - c['o_la']) / c['s_la']
        e1, e2 = abs(c['sig_dt'] / c['s_dt']), abs(c['sig_la'] / c['s_la'])
        w1, w2 = np.where(np.isfinite(v1), e1 ** -2, 0), np.where(np.isfinite(v2), e2 ** -2, 0)
        with np.errstate(all='ignore'):
            v[m], e[m] = (np.nan_to_num(v1) * w1 + np.nan_to_num(v2) * w2) / (w1 + w2), (w1 + w2) ** -.5
    return np.clip(v, -250, 250), e


def groups(h):
    b = np.stack([(h[f'w{2 * g + 1}_amp_on'].notna() & h[f'w{2 * g + 2}_amp_on'].notna()).to_numpy() for g in range(4)], 1)
    p1, p2 = h.p1_amp_on.notna().to_numpy(), h.p2_amp_on.notna().to_numpy()
    return np.where(b.sum(1) == 1, b.argmax(1), -1), np.where(p1 & ~p2, 1, np.where(p2 & ~p1, 2, 0))


# ---- the wide estimator ---------------------------------------------------------------------------------------------------------
TG = np.linspace(-1.8, 1.8, 361)


def wide(t, h, arm, cal, off):
    """Slopes from everything but a good chamber angle.  t needs u_mm, v_mm, tu_n, tv_n (the poor chamber slopes)."""
    g = GEOM[arm]
    grp, bar = groups(h)
    ow, op = off[arm]
    L = np.exp(-.5 * (TG[None] / PRIOR[0]) ** 2 - .5 * ((TG[None] - t.tu_n.to_numpy()[:, None]) / BTAN[0]) ** 2) + 1e-6 * np.exp(-.5 * (TG[None] / PRIOR[0]) ** 2)
    uw = t.u_mm.to_numpy()[:, None] + g['L_wall'] * TG[None] - ow
    lo = np.where(grp >= 0, SA.WALL_EDGES[grp.clip(0)], -1e3)[:, None]
    L = L * np.where((uw > lo - 5) & (uw < np.where(grp[:, None] >= 0, lo + 100, 1e3) + 5), 1, 1e-4)
    up = t.u_mm.to_numpy()[:, None] + g['L_plas'] * TG[None] - op
    in_bar = np.where(bar[:, None] == 1, (up > g['plas_lo'] - 5) & (up < g['plas_gap'] + 5), np.where(bar[:, None] == 2, (up > g['plas_gap'] - 5) & (up < g['plas_hi'] + 5), True))
    L = L * np.where(in_bar, 1, 1e-4)
    L /= L.sum(1, keepdims=True)
    tu = L @ TG
    su = np.sqrt(np.maximum(L @ TG ** 2 - tu ** 2, 0))
    vw, ev = wall_v(h, grp, cal, arm)
    s = [(np.zeros(len(t)), np.full(len(t), PRIOR[1])), (t.tv_n.to_numpy(), np.full(len(t), BTAN[1])), ((vw - t.v_mm.to_numpy()) / g['L_wall'], ev / g['L_wall'])]
    n, w = np.zeros(len(t)), np.zeros(len(t))
    for x, e in s:
        k = np.isfinite(x) & np.isfinite(e) & (np.abs(x) < 2.5)
        n[k] += x[k] / e[k] ** 2
        w[k] += e[k] ** -2
    return tu, n / w, su, w ** -.5


def mpv_bars(HA, S):
    """Peak of the minimum-ionising signal per plastic bar, mV per 20 mm: truncated Landau fit, as scint_ecal does.  Path length: `own`
    slopes for A, C, D, the opposite chamber's and the wide slopes for B."""
    out, rows = {}, []
    for a in ARMS:
        out[a] = {}
        for b in (1, 2):
            P = S[a]
            m = (P.bar == b) & (P.d_edge_p > 20) & (P.d_gap_p > 15) & P.pa_on.notna() & P.wboth_on & ~P.psat
            x, cs, need = P.e_mv[m].to_numpy(), P.cos[m].to_numpy(), (P.ntof_arm[m] == a).to_numpy()
            med = np.median(x)
            f = LD.fit_trunc(x, np.maximum(np.where(need, PLAS_THR[a] * cs, 0), 0.55 * med), 2.6 * med, res_prior=(0.18, 0.05))
            out[a][b] = f['mpv']
            rows.append(dict(arm=a, bar=b, n=len(x), median=med, mpv=f['mpv'], mpv_err=f['mpv_err']))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'mip_per_bar.csv', index=False)
    print(R.round(1).to_string(index=False))
    return out


def rate(x):
    n, k, o = len(x), int(x.lf_on.sum()), int(x.lf_off.sum())
    p = k / n if n else np.nan
    return dict(n=n, fired=k, off=o, eff=(p - o / n) / (1 - o / n) if n else np.nan, err=np.sqrt(p * (1 - p) / n) if n else np.nan)


def main():
    HA, T = load()
    cal = wall_calib(HA, T)
    pd.DataFrame([dict(arm=a, group=k, **v) for (a, k), v in cal.items()]).to_csv(OUT / 'wall_v_calib.csv', index=False)
    off = offsets()
    S = {}
    # opposite chamber's line
    for a in ARMS:
        near = OPP[a]
        if near == 'B':
            continue
        t = single(T, near, 'gated')
        u, v, tu, tv = to_arm(t[['p0_x', 'p0_y', 'p0_z']].to_numpy(float), t[['d_x', 'd_y', 'd_z']].to_numpy(float), a)
        P = fired(cross(u, v, tu, tv, a, off[a]), HA[a].loc[t.eid])
        S['opp', a] = P.assign(eid=t.eid, ntof_arm=t.ntof_arm, u0=u, v0=v, tu=tu, tv=tv, arm=a)
    # own chamber
    for a in 'ACD':
        t = single(T, a, 'q')
        t = t[(t.tanx.abs() < TMAX) & (t.tany.abs() < TMAX) & (t.x_local.abs() < 200) & (t.y_local.abs() < 200)].reset_index(drop=True)
        P = fired(cross(t.u_mm, t.v_mm, t.tanx, t.tany, a, off[a]), HA[a].loc[t.eid])
        S['own', a] = P.assign(eid=t.eid, ntof_arm=t.ntof_arm, tu=t.tanx, tv=t.tany, arm=a, gated=t.gated)
    # position of the own chamber, poor angle
    for a in ARMS:
        t = single(T, a, 'q')
        if a == 'B':
            t['tu_n'], t['tv_n'] = t.x_w * 1000 / VB, -t.y_w * 1000 / VB
        else:
            t['tu_n'], t['tv_n'] = t.tanx + RNG.normal(0, BTAN[0], len(t)), t.tany + RNG.normal(0, BTAN[1], len(t))
        t = t[(t.tu_n.abs() < TMAX) & (t.tv_n.abs() < TMAX) & (t.x_local.abs() < 200) & (t.y_local.abs() < 200)].reset_index(drop=True)
        tu, tv, su, sv = wide(t, HA[a].loc[t.eid], a, cal, off)
        P = fired(cross(t.u_mm, t.v_mm, tu, tv, a, off[a]), HA[a].loc[t.eid])
        S['wide', a] = P.assign(eid=t.eid, ntof_arm=t.ntof_arm, tu=tu, tv=tv, sd_u=su * GEOM[a]['L_ls'], sd_v=sv * GEOM[a]['L_ls'], arm=a)
    ref = {a: S['own', a] for a in 'ACD'}
    ref['B'] = pd.concat([S['wide', 'B'], S['opp', 'B'][~S['opp', 'B'].eid.isin(S['wide', 'B'].eid)]], ignore_index=True)
    mpv = mpv_bars(HA, ref)
    json.dump({a: {str(b): v for b, v in m.items()} for a, m in mpv.items()}, open(OUT / 'mpv.json', 'w'))
    rows = []
    for (s, a), P in S.items():
        P['tag'] = tagged(P, mpv[a]).to_numpy()
        rows.append(dict(sample=s, arm=a, tracks=len(P), **rate(P[P.tag]), amp_med=P.la[P.tag & P.lf_on].median()))
    for a in ARMS:
        h = HA[a]
        grp, bar = groups(h)
        r = np.where(bar == 1, h.p1_amp_on / mpv[a][1], h.p2_amp_on / mpv[a][2])
        m = (grp >= 0) & (bar > 0) & (r > .6 / .85) & (r < 2.5)
        v, e = wall_v(h, grp, cal, a)
        P = pd.DataFrame(dict(eid=h.index, arm=a, grp=grp, bar=bar, v_w=v, lf_on=h.l_amp_on.notna(), lf_off=h.l_amp_off.notna(), la=h.l_amp_on, tag=m, ntof_arm=h.ntof_arm)).reset_index(drop=True)
        S['scint', a] = P
        rows.append(dict(sample='scint', arm=a, tracks=len(P), **rate(P[m]), amp_med=P.la[m & P.lf_on].median()))
        far = groups(HA[OPP[a]])
        x = P[m & (far[0] >= 0) & (far[1] > 0)]
        rows.append(dict(sample='scint+opposite stack', arm=a, tracks=len(P), **rate(x), amp_med=x.la.median()))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / 'overall.csv', index=False)
    print(R.round(3).to_string(index=False))
    for s in ('own', 'opp', 'wide', 'scint'):
        pd.concat([P for (q, a), P in S.items() if q == s], ignore_index=True).to_parquet(OUT / f'muons_{s}.parquet', index=False)


if __name__ == '__main__':
    main()
