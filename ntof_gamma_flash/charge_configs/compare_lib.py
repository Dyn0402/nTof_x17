"""compare_lib.py -- load the all-sub-run table, select configurations, fit common-slope Q(V) curves, plot."""
import os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, 'results', 'flash_charge_all_subruns.csv')
FIG = '/media/ucla/work/nTof_x17/gamma_flash/out/charge_configs'
SIG_INT = 0.07      # intrinsic sub-run-to-sub-run scatter in ln Q added to every point (beam mix, gain wander)

def load():
    a = pd.read_csv(CSV).fillna({'flags': ''})
    a['n'] = a.run.str.extract(r'run_(\d+)')[0].astype(int)
    a['t'] = pd.to_datetime(a.date)
    a['usable'] = a.quality.isin(['ok', 'detrended'])
    return a

def sel(a, runs, det, drift=None, dtol=30, per='p', usable=True):
    """Usable sub-runs of the given runs and chamber.  per='p' charge per 1e12 protons, 'pulse' per pulse."""
    s = a[a.run.isin([f'run_{r}' if isinstance(r, int) else r for r in runs]) & (a.det == det)]
    if usable: s = s[s.usable]
    if drift is not None: s = s[(s.drift_v - drift).abs() < dtol]
    s = s.copy()
    if per == 'p': s['y'], s['ey'] = s.q_per_1e12p_nc, s.q_per_1e12p_err_nc
    else: s['y'], s['ey'] = s.q_use_nc, s.q_use_err_nc
    return s[(s.y > 0) & np.isfinite(s.y) & np.isfinite(s.ey)]

def fit_common(groups, v0=None):
    """groups: list of DataFrames (one per configuration, same chamber).  Fit
        ln y = a_g + s (V - v0) [+ c (V - v0)^2 / 100  if the voltage range exceeds 45 V]
    with slope (and curvature) common to all configurations, Huber-weighted (c = 2).  If all points sit within 8 V of
    each other the slope is dropped (fixed-voltage mode).  The curvature is needed on chambers C and D, whose charge
    saturates at high voltage; a single exponential then biases the ratio."""
    V, Y, S, G = [], [], [], []
    for g, d in enumerate(groups):
        V += list(d.resist_v); Y += list(np.log(d.y)); S += list(np.hypot(d.ey / d.y, SIG_INT)); G += [g] * len(d)
    V, Y, S, G = map(np.asarray, (V, Y, S, G))
    ng = len(groups)
    if min(np.bincount(G, minlength=ng)) < 2: return None
    if v0 is None: v0 = float(np.mean(V))
    fixed = bool(np.ptp(V) < 8)
    quad = (not fixed) and bool(np.ptp(V) > 45)
    nl = 0 if fixed else (2 if quad else 1)
    X = np.zeros((V.size, ng + nl))
    if nl >= 1: X[:, 0] = V - v0
    if nl == 2: X[:, 1] = (V - v0) ** 2 / 100.0
    for g in range(ng): X[G == g, g + nl] = 1
    W0 = 1 / S ** 2; W = W0.copy()
    for _ in range(6):
        A = X.T @ (X * W[:, None]); cov = np.linalg.inv(A); p = cov @ (X.T @ (W * Y))
        z = np.abs((Y - X @ p) / S)
        W = W0 * np.minimum(1.0, 2.0 / np.maximum(z, 1e-9))
    res = (Y - X @ p) / S
    chi2 = float(np.sum(np.minimum(np.abs(res), 2.0) ** 2)); dof = V.size - X.shape[1]
    scale = max(1.0, np.sqrt(chi2 / dof)) if dof > 0 else 1.0
    cov = cov * scale ** 2
    slope = 0.0 if fixed else p[0]; ds = 0.0 if fixed else np.sqrt(cov[0, 0])
    curv = p[1] if quad else 0.0
    return dict(slope=slope, ds=ds, curv=curv, a=p[nl:], cov=cov[nl:, nl:], chi2=chi2, dof=dof, scale=scale, v0=v0, n=V.size, fixed=fixed, quad=quad)

def ratio_at(fit, g1, g0, v):
    """ln ratio (g1/g0) at voltage v and its error (common slope: independent of v except via a_g offsets)."""
    sh = (v - fit['v0'])  # slope cancels in the difference when the slope is common
    dl = fit['a'][g1] - fit['a'][g0]
    c = fit['cov']; var = c[g1, g1] + c[g0, g0] - 2 * c[g1, g0]
    return dl, np.sqrt(max(var, 0))

def overlap(groups):
    lo = max(d.resist_v.min() for d in groups); hi = min(d.resist_v.max() for d in groups)
    return lo, hi

def cluster_ids(d, nclu_min=4):
    """Cluster label per sub-run: its run if the configuration has >= nclu_min runs, otherwise blocks of 6 consecutive
    sub-runs of a run (a run is then too few clusters to resample)."""
    d = d.sort_values('t')
    if d.run.nunique() >= nclu_min: return d.run.values, d.index
    lab = []
    for r, g in d.groupby('run', sort=False):
        lab += [f'{r}:{k // 6}' for k in range(len(g))]
    d2 = pd.concat([g for _, g in d.groupby('run', sort=False)])
    return np.array(lab), d2.index

def boot_ratio(gs, v0, k, ref, nb=300, seed=11):
    """Cluster bootstrap of ln ratio (cfg k / ref): resample clusters within each configuration."""
    rng = np.random.default_rng(seed)
    cl = []
    for d in gs:
        lab, idx = cluster_ids(d)
        dd = d.loc[idx]
        cl.append([(l, dd[lab == l]) for l in pd.unique(lab)])
    out = []
    for _ in range(nb):
        gb = []
        for c in cl:
            pick = rng.integers(0, len(c), len(c))
            gb.append(pd.concat([c[i][1] for i in pick]))
        f = fit_common(gb, v0)
        if f is None: continue
        out.append(f['a'][k] - f['a'][ref])
    return float(np.std(out, ddof=1)) if len(out) > 20 else np.nan

def compare(a, name, cfgs, dets='ABCD', drift=None, per='p', dtol=30, ref=0, selfun=None, vwin=None):
    ref0 = ref
    """cfgs: dict label -> list of runs (ref first).  ratio = cfg / ref evaluated at the middle of the overlap in
    resist HV; only points inside the overlap (+-2 V) enter the fit.  ln error = max(analytic scaled, cluster bootstrap)."""
    labs0 = list(cfgs)
    out = []; data = {}
    for det in dets:
        labs = list(labs0); ref = ref0
        gs0 = [(selfun or sel)(a, cfgs[l], det, drift, dtol, per) for l in labs0]
        if len(gs0[ref]) < 2:
            for l in labs0:
                if l != labs0[ref0]: out.append(dict(comparison=name, det=det, cfg=l, ref=labs0[ref0], status='too few usable points %s' % [len(g) for g in gs0]))
            data[det] = (gs0, None, gs0, labs0); continue
        keepk = [k for k, g in enumerate(gs0) if len(g) >= 2]
        for k in range(len(labs)):
            if k not in keepk and k != ref:
                out.append(dict(comparison=name, det=det, cfg=labs[k], ref=labs[ref], status='too few usable points %s' % [len(g) for g in gs0]))
        if len(keepk) < 2:
            data[det] = (gs0, None, gs0, labs0); continue
        # work on the configurations that have data (indices into the reduced list)
        labs_all, gs0_all, ref_all = labs, gs0, ref
        labs = [labs_all[k] for k in keepk]; gs0 = [gs0_all[k] for k in keepk]; ref = keepk.index(ref_all)
        lo, hi = overlap(gs0)
        if hi >= lo - 1.5:
            v0 = 0.5 * (lo + hi); status = 'overlap %.0f-%.0f V' % (lo, hi)
            gs = [g[(g.resist_v >= lo - 2) & (g.resist_v <= hi + 2)] for g in gs0]
        else:
            gap = lo - hi; v0 = 0.5 * (lo + hi); status = 'NO OVERLAP (gap %.0f V)' % gap
            gs = gs0
        f = fit_common(gs, v0)
        data[det] = (gs0, f, gs, labs)
        if f is None:
            for l in labs:
                if l != labs[ref]: out.append(dict(comparison=name, det=det, cfg=l, ref=labs[ref], status='fit failed ' + status))
            continue
        for k, l in enumerate(labs):
            if k == ref: continue
            dl, e = ratio_at(f, k, ref, v0)
            eb = boot_ratio(gs, v0, k, ref)
            et = max(e, eb) if np.isfinite(eb) else e
            out.append(dict(comparison=name, det=det, cfg=l, ref=labs[ref], status=status, v_eval=v0,
                            ratio=float(np.exp(dl)), ln_ratio=dl, ln_err_fit=e, ln_err_boot=eb, ln_err=et,
                            slope_per_V=f['slope'], slope_err=f['ds'], efold_V=1 / f['slope'] if f['slope'] > 0 else np.nan, curv=f['curv'],
                            chi2_dof=f['chi2'] / max(f['dof'], 1), n_pts=f['n'], n_by_cfg='/'.join(str(len(g)) for g in gs),
                            n_runs='/'.join(str(g.run.nunique()) for g in gs)))
    return pd.DataFrame(out), data

def combine(df, sys_ln=0.0):
    """Combine chambers: weighted mean of ln ratio; error = max(stat, scatter/sqrt(N)) (+ sys_ln in quadrature)."""
    res = []
    for cfg, g in df.dropna(subset=['ln_ratio']).groupby('cfg'):
        g = g[~g.status.str.contains('NO OVERLAP')]
        if len(g) == 0: continue
        x = g.ln_ratio.values; e = g.ln_err.values
        w = 1 / np.maximum(e, 1e-3) ** 2
        m = float(np.sum(w * x) / np.sum(w)); stat = float(1 / np.sqrt(np.sum(w)))
        sc = float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) >= 2 else np.nan
        tot = float(np.sqrt(max(stat, sc if np.isfinite(sc) else 0) ** 2 + sys_ln ** 2))
        res.append(dict(cfg=cfg, n_det=len(x), ratio=np.exp(m), ln_mean=m, ln_stat=stat, ln_scatter_mean=sc, ln_err=tot,
                        ratio_lo=np.exp(m - tot), ratio_hi=np.exp(m + tot), sys_ln=sys_ln,
                        dets=''.join(g.det), chi2_chambers=float(np.sum(((x - m) / np.maximum(e, 1e-3)) ** 2)), spread_ln=float(np.std(x, ddof=1)) if len(x) > 1 else np.nan))
    return pd.DataFrame(res)

COL = {0: '#1f4e79', 1: '#c0504d', 2: '#2e8b57', 3: '#b8860b'}
def plot(name, data, cfgs, title, fn, per='p', dets='ABCD'):
    labs = list(cfgs)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8), sharey=False)
    for ax, det in zip(axs, 'ABCD'):
        ax.set_title('chamber ' + det, fontsize=10)
        if det not in data: ax.axis('off'); continue
        dd = data[det]
        gs, f = dd[0], dd[1]
        gsf = dd[2] if len(dd) > 2 else gs
        labs_d = dd[3] if len(dd) > 3 else labs
        if f is not None: gs = gsf
        for k, (l, g) in enumerate(zip(labs_d, gs)):
            ax.errorbar(g.resist_v, g.y, g.ey, fmt='o', ms=4, color=COL[labs.index(l)], label=f'{l} (n={len(g)})', alpha=.85)
        if f is not None:
            vv = np.linspace(min(g.resist_v.min() for g in gsf), max(g.resist_v.max() for g in gsf), 50)
            for k in range(len(labs_d)):
                ax.plot(vv, np.exp(f['a'][k] + f['slope'] * (vv - f['v0']) + f['curv'] * (vv - f['v0']) ** 2 / 100.0), '-', color=COL[labs.index(labs_d[k])], lw=1.2)
            ax.axvline(f['v0'], color='grey', ls=':', lw=.8)
        ax.set_yscale('log'); ax.set_xlabel('resist HV [V]'); ax.grid(alpha=.3, which='both')
        ax.legend(fontsize=7)
    axs[0].set_ylabel('Q per 1e12 protons [nC]' if per == 'p' else 'Q per pulse [nC]')
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    os.makedirs(FIG, exist_ok=True); fig.savefig(os.path.join(FIG, fn), dpi=130); plt.close(fig)
