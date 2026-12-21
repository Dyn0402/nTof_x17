"""How much of the clean-event angle spread that Paper II sec. 5 calls the remainder goes away with the per-mounting
spline maps of the bench re-finalization (2026-11-24, rerun/calib/phimap: tilt potential + position-dependent SCALE)?
Join phimap/final/<row>.parquet (ridx -> bow_gate_table row) for the mapped units; same clean selection and residual
convention as remainder_phase.py. Arms: P = pass-1 angle, run line + 2-fold CV 40 mm cell medians removed (the sec. 5 convention);
M = map CV angle (x_tan_final_cv), run line removed only; M40 = map CV + 40 mm cells.  Toy floors (rerun/paper1_floor
README, toy_all): A 0.42/0.48, B 0.38/0.51, D 0.45/0.76."""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import remainder_phase as R
F = '/media/ucla/work/claude-jobs/d006ab29/phimap/final/'
UNITS = {'A': ('A_0627', 'A_0625'), 'B': ('B_0622',), 'D': ('D_0626',)}
TOY = {'A': (.42, .48), 'B': (.38, .51), 'D': (.45, .76)}
def load(ch):
    det = R.DET[ch]; D = []
    for f in sorted(glob.glob(F + f'*__{det}.parquet')):
        m = pd.read_parquet(f)
        if not m.unit.isin(UNITS[ch]).any(): continue
        p = f[len(F):].split('__'); g = R.B + f'{p[1]}/{p[2]}/{det}/wft/bow_gate_table.parquet'
        if not os.path.exists(g): continue
        d = pd.read_parquet(g).iloc[m.ridx.values].reset_index(drop=True)
        for c in ('x_tan_final_cv', 'y_tan_final_cv', 'x_excl', 'y_excl', 'unit'): d[c] = m[c].values
        d['run'] = p[1] + '/' + p[2]; D.append(d)
    d = pd.concat(D, ignore_index=True)
    m = (d.Chi2X < 1) & (d.Chi2Y < 1) & (d.NClusX >= 4) & (d.NClusY >= 4) & ~d.spark & (d.n_tracks == 1) & d.x_ok & d.y_ok & d.x_quality_ok & d.y_quality_ok
    m &= (d.ref_mesh_x > 35) & (d.ref_mesh_x < 363) & (d.ref_mesh_y > 35) & (d.ref_mesh_y < 363) & (d.tan_ref_x.abs() < .36) & (d.tan_ref_y.abs() < .36)
    m &= ((d.x_p0 - d.ref_mesh_x).abs() < 3) & ((d.y_p0 - d.ref_mesh_y).abs() < 3) & ~d.x_excl.astype(bool) & ~d.y_excl.astype(bool)
    m &= d.x_tan_final_cv.notna() & d.y_tan_final_cv.notna()
    if ch == 'D': m &= d.ref_mesh_x > 205
    d = d[m].copy(); d['clean'] = (d.x_n_sat_strips == 0) & (d.y_n_sat_strips == 0)
    pr = (.5 * (d.x_q_sum + d.y_q_sum)).groupby(d.run).rank(pct=True); d['clean'] &= (pr > .1) & (pr < .8)
    cell = (d.x_p0 // 40).astype(int) * 100 + (d.y_p0 // 40).astype(int)
    for v in 'xy':
        for arm, col, cells in (('P', f'{v}_tan_theta', True), ('M', f'{v}_tan_final_cv', False), ('M40', f'{v}_tan_final_cv', True)):
            dd = np.degrees(np.arctan(d[col]) - np.arctan(d[f'tan_ref_{v}']))
            for r, g in dd.groupby(d.run):
                t = d.loc[g.index, f'tan_ref_{v}']; k = g.abs() < 5; c = np.polyfit(t[k], g[k], 1); dd.loc[g.index] = g - np.polyval(c, t)
            if cells:                                                    # 2-fold cross-validated 40 mm cell medians (pooled over the unit's runs)
                fold = (np.arange(len(d)) % 2); out = dd.copy()
                for f in (0, 1):
                    tr = fold != f; med = dd[tr].groupby(cell[tr]).median(); out[~tr] = dd[~tr] - cell[~tr].map(med).fillna(0).values
                dd = out
            d[f'{arm}_{v}'] = dd
    return d
if __name__ == '__main__':
    for ch in (sys.argv[1:] or ['A', 'B', 'D']):
        d = load(ch)
        for lab, sel in (('all matched', np.ones(len(d), bool)), ('clean', d.clean.values)):
            c = d[sel]; print(f'=== {ch} {lab}: n {len(c)}')
            for i, v in enumerate('xy'):
                s = {}
                for arm in ('P', 'M', 'M40'):
                    u = c[f'{arm}_{v}'].values; u = u[np.abs(u) <= 5]; s[arm] = R.s68(u)
                    tb = np.abs(c[f'tan_ref_{v}'].values)
                    hn = c[f'{arm}_{v}'].values[tb < .05]; hn = hn[np.abs(hn) <= 5]; inc = c[f'{arm}_{v}'].values[tb > .15]; inc = inc[np.abs(inc) <= 5]
                    s[arm + '_hn'], s[arm + '_inc'] = R.s68(hn), R.s68(inc)
                t = TOY[ch][i]; U = lambda q: np.sqrt(max(q * q - t * t, 0))
                print(f'  {v.upper()}: s68 pass1+40mm {s["P"]:.3f} | map CV {s["M"]:.3f} | map CV+40mm {s["M40"]:.3f}   '
                      f'U=sqrt(s68^2-toy^2): {U(s["P"]):.2f} -> {U(s["M"]):.2f}  (U^2 {U(s["P"])**2:.3f} -> {U(s["M"])**2:.3f})   '
                      f'head-on |tan|<.05: {s["P_hn"]:.2f} -> {s["M_hn"]:.2f};  |tan|>.15: {s["P_inc"]:.2f} -> {s["M_inc"]:.2f}')
