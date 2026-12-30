"""common.py -- paths, geometry and the crossing / tagging code shared by the arm B studies (all four arms go through it)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ntof_scint_stack import ana as SA
from ntof_tracking.reco.geometry import U_HAT, V_HAT, W_HAT

ARMS = 'ABCD'
WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work'))
OUT = WORK / 'ntof_arm_b'
R5 = WORK / 'ntof_pass2' / 'stage3_r5'
SLIM = WORK / 'ntof_pass2' / 'ana_r5' / 'slim'
GEO = WORK / 'ntof_pass2' / 'ana_r5' / 'scint_stack' / 'geometry.csv'      # strip planes at 239.6 / 239.1 mm (pass 2)
OPP = dict(A='C', C='A', B='D', D='B')


def geometry() -> dict:
    G = pd.read_csv(GEO)
    out = {}
    for a in ARMS:
        g = G[(G.arm == a) & (G.run == 'run_145')].iloc[0].to_dict()
        g['plas_gap'] = 0.5 * (g['plas_u_1'] + g['plas_u_2'])
        g['plas_lo'], g['plas_hi'] = g['plas_u_1'] - SA.PLAS_HALF_U, g['plas_u_2'] + SA.PLAS_HALF_U
        out[a] = g
    return out


GEOM = geometry()


def to_arm(P, D, arm):
    """Line (points P, directions D, global mm) -> (u, v) at the arm's strip plane and slopes du/dw, dv/dw there."""
    w, dw = P @ W_HAT[arm], D @ W_HAT[arm]
    with np.errstate(all='ignore'):
        tu, tv = (D @ U_HAT[arm]) / dw, (D @ V_HAT) / dw
        s = GEOM[arm]['w_strip'] - w
        return P @ U_HAT[arm] + tu * s, P @ V_HAT + tv * s, tu, tv


def offsets() -> dict:
    """Alignment of wall and plastic in u, from the scint-stack pointing fit: A, C, D on pass 2 (ana_r5), B from beam_maps.py."""
    import json
    c = json.loads((GEO.parent / 'ana' / 'meta.json').read_text())['cal']
    c['B'] = json.loads((OUT / 'scint' / 'ana' / 'meta.json').read_text())['cal']['B']
    return {a: (c[a]['off_w'], c[a]['off_p']) for a in ARMS}


def cross(u, v, tu, tv, arm, off=None, g=None) -> pd.DataFrame:
    """Where a line crosses each layer of the arm.  Same rules and column names as mip_sample.crossings."""
    g = GEOM[arm] if g is None else g
    ow, op = (offsets()[arm] if off is None else off)
    P = pd.DataFrame(dict(u_w=u + g['L_wall'] * tu - ow, v_w=v + g['L_wall'] * tv, u_p=u + g['L_plas'] * tu - op,
                          v_p=v + g['L_plas'] * tv, u_l=u + g['L_ls'] * tu - g['u_ls'], v_l=v + g['L_ls'] * tv - g['v_ls'],
                          cos=1 / np.sqrt(1 + tu ** 2 + tv ** 2)))
    uw = P.u_w.to_numpy()
    grp = np.digitize(uw, SA.WALL_EDGES) - 1
    grp[(uw < SA.WALL_EDGES[0]) | (uw >= SA.WALL_EDGES[-1]) | ~np.isfinite(uw) | (P.v_w.abs() > SA.WALL_HALF_V)] = -1
    P['grp'] = grp
    P['d_edge_w'] = np.min(np.abs(uw[:, None] - SA.WALL_EDGES[None]), 1)
    up, vp = P.u_p.to_numpy(), P.v_p.to_numpy()
    on = (up >= g['plas_lo']) & (up <= g['plas_hi']) & (np.abs(vp) <= SA.PLAS_HALF_V)
    P['bar'] = np.where(on, np.where(up < g['plas_gap'], 1, 2), -1)
    P['d_gap_p'] = np.abs(up - g['plas_gap'])
    P['d_edge_p'] = np.minimum.reduce([up - g['plas_lo'], g['plas_hi'] - up, SA.PLAS_HALF_V - np.abs(vp)])
    P['on_l'] = (P.u_l.abs() <= SA.LS_HALF_U) & (P.v_l.abs() <= SA.LS_HALF_V)
    P['d_edge_l'] = np.minimum(SA.LS_HALF_U - P.u_l.abs(), SA.LS_HALF_V - P.v_l.abs())
    return P


def fired(P, H) -> pd.DataFrame:
    """What fired at the predicted place.  H: scint columns (hit_columns) in the row order of P."""
    P = P.copy()
    h = {c: H[c].to_numpy() for c in H.columns if c[0] in 'wpl' and '_' in c}
    for w in ('on', 'off'):
        e = np.stack([np.isfinite(h[f'w{n}_amp_{w}']) for n in range(1, 9)], 1)
        i = P.grp.to_numpy().clip(0)
        r = np.arange(len(P))
        P[f'wboth_{w}'] = (P.grp >= 0) & e[r, 2 * i] & e[r, 2 * i + 1]
        both = e[:, ::2] & e[:, 1::2]
        P[f'n_wg_{w}'], P[f'wg_{w}'] = both.sum(1), np.where(both.any(1), both.argmax(1), -1)
        p1, p2 = h[f'p1_amp_{w}'], h[f'p2_amp_{w}']
        P[f'pa_{w}'] = np.where(P.bar == 1, p1, np.where(P.bar == 2, p2, np.nan))
        P[f'po_{w}'] = np.where(P.bar == 1, p2, np.where(P.bar == 2, p1, np.nan))
        P[f'p1f_{w}'], P[f'p2f_{w}'] = np.isfinite(p1), np.isfinite(p2)
        P[f'lf_{w}'] = np.isfinite(h[f'l_amp_{w}'])
    P['psat'] = np.nan_to_num(np.where(P.bar == 1, h['p1_sat_on'], h['p2_sat_on'])) > 0
    P['la'] = h['l_amp_on']
    P['e_mv'] = P.pa_on * P.cos
    return P


def tagged(P, mpv, lo=0.6, hi=2.5, edge_p=20.0, gap=15.0, edge_l=20.0):
    """The C4 tag (scint_ecal.mip_selection + liquid_salvage.tagged): a minimum-ionising signal in the predicted plastic bar,
    both ends of the predicted wall group, the line on the cell at least 20 mm inside."""
    m = np.select([P.bar == 1, P.bar == 2], [mpv[1], mpv[2]], np.nan)
    r = P.e_mv / m
    return (P.bar > 0) & (P.d_edge_p > edge_p) & (P.d_gap_p > gap) & P.pa_on.notna() & P.wboth_on & ~P.psat & (r > lo) & (r < hi) & P.on_l & (P.d_edge_l > edge_l)
