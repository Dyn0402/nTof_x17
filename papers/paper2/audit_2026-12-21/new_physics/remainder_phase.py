"""Does the clean-event angle residual of the bench chambers depend on
 (1) the sub-pitch position of the track (x_p0 mod 0.78 mm), relative to the readout strip or to the resistive strip
     (registration phase phi(x,y) of rerun/paper1_gap/xasym_registration/results/one_phase.txt, joint fit),
 (2) the local registration phase phi itself (spread, not mean: the mean is removed by the 40 mm map),
 (3) the pillar shadow T (detector_rnd/pillars hexlat.Shade, chamber's own lattice and effective radius)?
Inputs: pass-1 bow_gate_table.parquet (local copies under /media/ucla/work/pillars/eos/...). Read-only.
Residual convention close to rerun/paper1_floor (FD): per-run median and d-vs-tan_ref line removed, 40 mm cell medians
removed, s68 over |d|<=5 deg. 'clean' ~ unsaturated, single, no spark, M3 chi2<1 NClus 4, amplitude 10-80 % per run.
usage: remainder_phase.py [A B D]"""
import sys, os, glob, json, numpy as np, pandas as pd
sys.path.insert(0, '/home/dylan/PycharmProjects/nTof_x17/detector_rnd/pillars')
B = '/media/ucla/work/pillars/eos/cosmic_bench/Analysis_pass1/'
DET = {'A': 'mx17_3', 'B': 'mx17_2', 'C': 'mx17_6', 'D': 'mx17_7', 'E': 'mx17_4'}
DP2 = {'mx17_2': .025**2/.0393, 'mx17_3': .023**2/.0358, 'mx17_4': .020**2/.0330, 'mx17_6': .018**2/.0242, 'mx17_7': .0225**2/.0368}
# registration phase, joint fit (one_phase.txt): phi = phi0 + a U + b W, U,W = (index-255.5)*0.0078 (100 mm units)
REG = {'A': (1.63, -.72, .22), 'B': (1.02, -.38, -1.62), 'D': (4.30, -1.14, .23), 'E': (2.41, -1.19, .38), 'C': (2.89, .44, .07)}
P = .78
s68 = lambda a: np.percentile(np.abs(a - np.median(a)), 68) if len(a) > 20 else np.nan
def boot(f, a, n=100, rng=np.random.default_rng(1)): return np.std([f(rng.choice(a, len(a))) for _ in range(n)])

def load(ch):
    det = DET[ch]; D = []
    for f in sorted(glob.glob(B + f'*/*/{det}/wft/bow_gate_table.parquet')):
        sub = f[len(B):].split('/')
        if not any(k in sub[1] for k in ('long_run', 'longer_run', 'short_run')): continue
        if det == 'mx17_3' and 'det3_det4' in f: continue           # degraded 23 June night
        if det == 'mx17_2' and '6-17' in f: continue
        d = pd.read_parquet(f); d['run'] = sub[0] + '/' + sub[1]; D.append(d)
    d = pd.concat(D, ignore_index=True)
    m = (d.Chi2X < 1) & (d.Chi2Y < 1) & (d.NClusX >= 4) & (d.NClusY >= 4) & ~d.spark & (d.n_tracks == 1)
    m &= d.x_ok & d.y_ok & d.x_quality_ok & d.y_quality_ok
    m &= (d.ref_mesh_x > 35) & (d.ref_mesh_x < 363) & (d.ref_mesh_y > 35) & (d.ref_mesh_y < 363)
    m &= (d.tan_ref_x.abs() < .36) & (d.tan_ref_y.abs() < .36)
    m &= ((d.x_p0 - d.ref_mesh_x).abs() < 3) & ((d.y_p0 - d.ref_mesh_y).abs() < 3)
    if det == 'mx17_7': m &= d.ref_mesh_x > 205
    d = d[m].copy()
    d['clean'] = (d.x_n_sat_strips == 0) & (d.y_n_sat_strips == 0)
    q = .5 * (d.x_q_sum + d.y_q_sum); lo = d.groupby('run')['x_q_sum'].transform(lambda s: 0) + 0
    pr = q.groupby(d.run).rank(pct=True); d['clean'] &= (pr > .1) & (pr < .8)
    for v in 'xy':
        dd = np.degrees(np.arctan(d[f'{v}_tan_theta']) - np.arctan(d[f'tan_ref_{v}']))
        for r, g in dd.groupby(d.run):                                  # per-run line in tan_ref
            t = d.loc[g.index, f'tan_ref_{v}']; k = g.abs() < 5
            c = np.polyfit(t[k], g[k], 1); dd.loc[g.index] = g - np.polyval(c, t)
        cell = (d.x_p0 // 40).astype(int) * 100 + (d.y_p0 // 40).astype(int)
        dd -= dd.groupby([cell, d.run]).transform('median')
        d['d' + v] = dd
    d['phx'] = (d.x_p0 / P) % 1.; d['phy'] = (d.y_p0 / P) % 1.
    U, W = (d.x_p0 - 255.5 * P) / 100., (d.y_p0 - 255.5 * P) / 100.
    f0, a, b = REG[ch]; d['phi'] = (f0 + a * U + b * W) % (2 * np.pi)
    d['phiU'] = (f0 - a * U + b * W) % (2 * np.pi)                      # orientation check (x axis reversed)
    d['psi'] = (d.phx - d.phi / (2 * np.pi)) % 1.; d['psiU'] = (d.phx - d.phiU / (2 * np.pi)) % 1.
    return d.reset_index(drop=True)

def binned(d, var, col, nb=8, lo=0., hi=1.):
    e = np.linspace(lo, hi, nb + 1); rows = []
    for a, b in zip(e[:-1], e[1:]):
        u = d[col][(d[var] >= a) & (d[var] < b)].values; u = u[np.abs(u) <= 5]
        rows.append((len(u), np.median(u) if len(u) else np.nan, 1.2533 * u.std() / np.sqrt(max(len(u), 1)), s68(u), boot(s68, u) if len(u) > 20 else np.nan))
    r = np.array(rows); w = 1 / r[:, 2] ** 2; mu = (r[:, 1] * w).sum() / w.sum(); chi = (((r[:, 1] - mu) / r[:, 2]) ** 2).sum()
    vmean = np.average((r[:, 1] - mu) ** 2, weights=r[:, 0]) - np.average(r[:, 2] ** 2, weights=r[:, 0])  # bias-corrected var of the mean curve
    return r, chi, vmean

def T_shadow(ch, d):
    from hexlat import Lat, Shade
    R0 = json.load(open(f'/media/ucla/work/pillars/dead_{ch}.json'))['R']['0.35'][0]
    sh = Shade(Lat(ch), R0, DP2[DET[ch]], 28.5, .35)
    return sh(d.x_p0.values, d.y_p0.values, d.x_tan_theta.values, d.y_tan_theta.values), R0

if __name__ == '__main__':
    out = {}
    for ch in (sys.argv[1:] or ['A', 'B', 'D']):
        d = load(ch); c = d[d.clean]; o = dict(n_all=len(d), n_clean=len(c)); print(f'=== {ch}: {len(d)} matched, {len(c)} clean')
        for v in 'xy':
            u = c['d' + v].values; u = u[np.abs(u) <= 5]; o[f's68_clean_{v}'] = float(s68(u)); print(f'  clean s68 {v}: {s68(u):.3f}')
        tests = [('dx', 'phx', 'X vs x_p0 mod pitch (readout strip)'), ('dx', 'psi', 'X vs position rel. resistive strip'),
                 ('dx', 'psiU', 'X vs pos. rel. resistive strip (x reversed)'), ('dy', 'phy', 'Y vs y_p0 mod pitch'),
                 ('dy', 'phx', 'Y vs x_p0 mod pitch (control)')]
        for sub, sel in (('all', np.ones(len(c), bool)), ('normal', ((c.tan_ref_x.abs() < .1) & (c.tan_ref_y.abs() < .1)).values)):
            cc = c[sel]
            for col, var, lab in tests:
                r, chi, vm = binned(cc, var, col)
                key = f'{sub}:{col}:{var}'; o[key] = dict(rows=r.tolist(), chi2_flat=float(chi), var_meancurve=float(vm))
                print(f'  [{sub:6s}] {lab:45s} n {int(r[:,0].sum()):6d} median {" ".join(f"{m:+.2f}" for m in r[:,1])}  chi2/7 {chi:5.1f}  var(mean curve) {vm:+.4f} deg2 | s68 {" ".join(f"{s:.2f}" for s in r[:,3])}')
            for col in ('dx', 'dy'):
                r, chi, vm = binned(cc, 'phi' if ch != 'X' else 'phi', col, nb=6, lo=0, hi=2 * np.pi)
                o[f'{sub}:{col}:phi'] = dict(rows=r.tolist(), chi2_flat=float(chi))
                print(f'  [{sub:6s}] {col} vs local registration phase phi: n {" ".join(str(int(n)) for n in r[:,0])} s68 {" ".join(f"{s:.2f}±{e:.2f}" for s, e in zip(r[:,3], r[:,4]))}')
        T, R0 = T_shadow(ch, c); c = c.assign(T=T); o['R_eff'] = R0; o['T_mean'] = float(T.mean())
        e = [0, .01, .03, .06, .1, .15, .5]
        for col in ('dx', 'dy'):
            r, chi, vm = binned(c, 'T', col, nb=6); rows = []
            for a, b in zip(e[:-1], e[1:]):
                u = c[col][(c['T'] >= a) & (c['T'] < b)].values; u = u[np.abs(u) <= 5]; rows.append((a, b, len(u), float(np.median(u)), float(s68(u)), float(boot(s68, u))))
            o[f'T:{col}'] = rows
            lo_ = c[col][(c['T'] < .03)].values; lo_ = lo_[np.abs(lo_) <= 5]; al = c[col].values; al = al[np.abs(al) <= 5]
            ex = s68(al) ** 2 - s68(lo_) ** 2; o[f'T_excess2:{col}'] = float(ex)
            print(f'  {col} vs pillar shadow T (R_eff {R0:.2f}, <T> {T.mean():.3f}): ' + '; '.join(f'T {a:.2f}-{b:.2f} n {n} med {m:+.2f} s68 {s:.2f}±{eb:.2f}' for a, b, n, m, s, eb in rows))
            print(f'     s68^2(all clean) - s68^2(T<0.03) = {ex:+.3f} deg2  -> {np.sign(ex)*np.sqrt(abs(ex)):+.2f} deg in quadrature')
        out[ch] = o
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'remainder_phase.json'), 'w'), indent=1, default=float)
