"""resolution.py -- how well the lines of each arm point at its wall and plastic, and whether B's axes have the right sign.

  1. beam: late single tracks (angle: b_tanx for B, r5 for A, C, D).  Fraction whose predicted wall group / plastic bar is the one
     that fired, when exactly one fired and the prediction is not at an edge.
  2. run_149, wall group from the chamber alone (`wide` without wall and plastic): B against A, C, D with the same angle error added.
  3. run_149: chamber B's position and slope against the line of a muon that crossed B and D (all triggers, no n_TOF needed), and the
     same with either axis of B mirrored.  D's axes are fixed by cosmic timing and PMT positions (COORDINATES.md), so this fixes B's.
  4. run_149: position on the liquid, `wide` against `own` and `opp`.
Writes resolution.csv, axes.csv, liquid_position.csv to $WORK_DATA/ntof_arm_b/.

    python -m ntof_scint_stack.arm_b.resolution
"""
import numpy as np
import pandas as pd

import ntof_scint_stack.arm_b.muons as M
from ntof_scint_stack.arm_b.common import ARMS, GEO, GEOM, OUT, R5, cross, fired, offsets, to_arm

RUNS = (116, 118, 145, 147, 156, 162)
s68 = lambda r: float(np.subtract(*np.nanquantile(r, [.84, .16])) / 2)
med = lambda r: float(np.nanmedian(r))


def right(P):
    w = (P.grp >= 0) & (P.n_wg_on == 1) & (P.d_edge_w > 12)
    b = (P.bar > 0) & (P.p1f_on ^ P.p2f_on) & (P.d_gap_p > 20) & (P.d_edge_p > 20)
    f = lambda k: (int(len(k)), float(k.mean()))
    return f(P.wg_on[w] == P.grp[w]) + f(np.where(P.p1f_on, 1, 2)[b] == P.bar[b])


def beam(off):
    rows = []
    c = ['arm', 'subrun', 'event_id', 'n_trk', 'u_mm', 'v_mm', 'tan_raw_x', 'tan_v_raw', 't_since_flash_ns'] + M.HC
    for a in ARMS:
        d = OUT / 'scint' / 'tracks' if a == 'B' else GEO.parent / 'tracks'
        t = pd.concat([pd.read_parquet(d / f'stack_run_{r}.parquet', columns=c, filters=[('arm', '==', a)]).assign(run=f'run_{r}') for r in RUNS], ignore_index=True)
        t = t[(t.t_since_flash_ns > 27e6) & (t.n_trk == 1)].reset_index(drop=True)
        P = fired(cross(t.u_mm, t.v_mm, t.tan_raw_x, t.tan_v_raw, a, off[a]), t[M.HC])
        rows.append(dict(test='beam', arm=a, cls='all', **dict(zip(('n_wall', 'right_group', 'n_bar', 'right_bar'), right(P)))))
        if a == 'B':
            q = pd.concat([pd.read_parquet(f, columns=['event_id', 'b_quality'], filters=[('arm', '==', 'B'), ('gated', '==', True)]).assign(
                run='_'.join(f.stem.split('_')[1:3]), subrun='_'.join(f.stem.split('_')[3:])) for r in RUNS for f in R5.glob(f'tracks_run_{r}_stat*.parquet')])
            k = t[['run', 'subrun', 'event_id']].astype({'subrun': str}).merge(q.drop_duplicates(['run', 'subrun', 'event_id']), on=['run', 'subrun', 'event_id'], how='left').b_quality.astype(str)
            for x in ('I', 'II', 'III'):
                rows.append(dict(test='beam', arm=a, cls=x, **dict(zip(('n_wall', 'right_group', 'n_bar', 'right_bar'), right(P[(k == x).to_numpy()])))))
    return rows


def cosmic(HA, T, off):
    rows = []
    for a in ARMS:
        t = M.single(T, a, 'q')
        t = t[(t.ntof_arm == a) & (t.x_local.abs() < 200) & (t.y_local.abs() < 200)].reset_index(drop=True)
        if a == 'B':
            tu, tv = t.x_w * 1000 / M.VB, -t.y_w * 1000 / M.VB
            vers = (('chamber B', tu, tv),)
        else:
            vers = (('good angle', t.tanx, t.tany), ('angle error 0.22 added', t.tanx + M.RNG.normal(0, M.BTAN[0], len(t)), t.tany + M.RNG.normal(0, M.BTAN[1], len(t))))
        for lab, x, y in vers:
            k = ((x.abs() < M.TMAX) & (y.abs() < M.TMAX)).to_numpy()
            fu, fv = (1, 1) if lab == 'good angle' else [p ** 2 / (p ** 2 + e ** 2) for p, e in zip(M.PRIOR, M.BTAN)]
            P = fired(cross(t.u_mm[k].reset_index(drop=True), t.v_mm[k].reset_index(drop=True), fu * x[k].reset_index(drop=True), fv * y[k].reset_index(drop=True), a, off[a]), HA[a].loc[t.eid[k]])
            rows.append(dict(test='run_149', arm=a, cls=lab, **dict(zip(('n_wall', 'right_group', 'n_bar', 'right_bar'), right(P)))))
    return rows


def axes():
    c = ['subrun', 'event_id', 'arm', 'gated', 'x_quality_ok', 'y_quality_ok', 'x_local', 'y_local', 'x_w', 'y_w'] + [f'{p}_{x}' for p in ('p0', 'd') for x in 'xyz']
    d = pd.concat([pd.read_parquet(x, columns=c) for x in sorted(R5.glob('tracks_run_149*.parquet'))], ignore_index=True)
    d = d[d.x_quality_ok.fillna(False).astype(bool) & d.y_quality_ok.fillna(False).astype(bool)]
    k = ['subrun', 'event_id']
    d = d[~d.duplicated(k + ['arm'], keep=False)]
    rows = []
    for near, far in (('D', 'B'), ('A', 'C'), ('C', 'A')):
        t = d[(d.arm == near) & d.gated.astype(bool)]
        u, v, tu, tv = to_arm(t[['p0_x', 'p0_y', 'p0_z']].to_numpy(float), t[['d_x', 'd_y', 'd_z']].to_numpy(float), far)
        m = t[k].assign(u=u, v=v, un=t.x_local + GEOM[near]['u_mm'], vn=t.y_local).merge(d[d.arm == far], on=k)
        uf = m.x_local + GEOM[far]['u_mm']
        ok = lambda a, b: int(((a.abs() < 60) & (b.abs() < 60)).sum())
        r = dict(near=near, far=far, pairs=len(m), agree=ok(uf - m.u, m.y_local - m.v), agree_u_mirrored=ok(-uf - m.u, m.y_local - m.v), agree_v_mirrored=ok(uf - m.u, -m.y_local - m.v))
        g = ((uf - m.u).abs() < 60) & ((m.y_local - m.v).abs() < 60)
        r.update(sig_u=1.4826 * med(abs(uf - m.u)[g]), sig_v=1.4826 * med(abs(m.y_local - m.v)[g]))
        L = GEOM[near]['w_strip'] + GEOM[far]['w_strip']
        for p, l in (('x', (uf + m.un) / L), ('y', (m.y_local - m.vn) / L)):       # u axes of opposite arms are antiparallel
            a, b, s = M.rob(l[g].to_numpy(float), m[f'{p}_w'][g].to_numpy(float) * 1000)
            e = (m[f'{p}_w'][g] * 1000 - b) / a - l[g]
            r.update({f'v_{p}': a, f'tan_err_{p}': 1.4826 * med(abs(e)), f'tan_s68_{p}': s68(e)})
        rows.append(r)
    return pd.DataFrame(rows)


def liquid():
    S = {s: pd.read_parquet(OUT / f'muons_{s}.parquet') for s in ('own', 'opp', 'wide')}
    rows = []
    for x, y in (('wide', 'own'), ('wide', 'opp'), ('own', 'opp')):
        for a in ARMS:
            m = S[x][S[x].arm == a].merge(S[y][S[y].arm == a], on='eid', suffixes=('', '_t'))
            m = m[m.wboth_on & m.pa_on.notna() & (m.bar > 0) & m.on_l_t]
            if len(m) > 5:
                du, dv = m.u_l - m.u_l_t, m.v_l - m.v_l_t
                rows.append(dict(sample=x, against=y, arm=a, n=len(m), med_u=med(du), s68_u=s68(du), med_v=med(dv), s68_v=s68(dv), within75_u=float((du.abs() < 75).mean()), within75_v=float((dv.abs() < 75).mean())))
    w = S['wide'][S['wide'].tag]
    print('error the wide estimator gives itself at the liquid, mm:\n', w.groupby('arm')[['sd_u', 'sd_v']].median().round(0).to_string())
    return pd.DataFrame(rows)


def main():
    off = offsets()
    HA, T = M.load()
    for n, f in (('axes', axes), ('liquid_position', liquid), ('resolution', lambda: pd.DataFrame(beam(off) + cosmic(HA, T, off)))):
        d = f()
        d.to_csv(OUT / f'{n}.csv', index=False)
        with pd.option_context('display.width', 220, 'display.max_columns', 30):
            print(d.round(3).to_string(index=False), '\n')


if __name__ == '__main__':
    main()
