"""compare_earlier.py -- matched-HV comparison fits for the Feb/May HV-current table.

Like charge_configs/compare_lib.py (July), but the fit is done on the charge itself, not on its logarithm, so that
sub-runs with a small or negative charge (common in Feb/May, where the flash current is 10-100 x smaller than in July)
enter without the bias of a 'Q > 0, S/N > 3' selection:

    Q_i = exp(a_g + s (V_i - V0) [+ c (V_i - V0)^2 / 100]),   sigma_i^2 = err_i^2 + (SIG_INT * model_i)^2,

slope s (and curvature c) common to the configurations, soft-L1 (Huber-like) loss.  The ratio of configuration k to the
reference is exp(a_k - a_0) at fixed voltage.  Its error is the larger of the fit error (scaled by sqrt(chi2/dof) when
> 1) and a cluster bootstrap (resampling runs, or blocks of 6 consecutive sub-runs when a configuration has < 4 runs).
Charge = matched-filter estimate per 1e12 protons (q_mf_per_1e12p_nc) unless stated.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L

SIG_INT = 0.07
NULL_INFL = {'feb': 2.0, 'd3': 1.8, 'd4': 1.7}
CSV = os.path.join(L.RES, 'flash_charge_earlier_subruns.csv')
CFG = os.path.join(L.RES, 'run_configuration_table.csv')


def load():
    a = pd.read_csv(CSV).fillna({'flags': ''})
    c = pd.read_csv(CFG)
    a = a.merge(c.rename(columns={'chamber': 'det'}).drop(columns=['start']), on=['campaign', 'run', 'n', 'det'], how='left')
    a['t'] = pd.to_datetime(a.date)
    a['usable'] = (a.pulse_rate_hz > 0.05) & (a.n_pulses >= 10) & ~a['flags'].str.contains('beam_off|hv_ramp|hv_off|no_beam_log') \
        & np.isfinite(a.q_mf_per_1e12p_nc) & np.isfinite(a.q_mf_err_per_1e12p_nc)
    a['y'] = a.q_mf_per_1e12p_nc
    # error = block-bootstrap error x the rms of the null-test pulls on low-signal sub-runs (|Q| < 0.5 nC per 1e12 p:
    # rms of the clipped pulls: 2.0 Feb, 1.8 May Det-3, 1.7 May Det-4; the bootstrap misses part of the correlated noise), floored at
    # 0.005 nC per 1e12 p (the 1 nA readback step of the n_TOF crate makes the bootstrap error 0 on a flat sub-run).
    # (The null value itself is not added: on high-signal sub-runs it carries part of the real signal, since the pulse
    # pattern repeats in the supercycle.)
    infl = np.where(a.campaign == 'feb_beam', NULL_INFL['feb'], np.where(a.det == 'mx17_3', NULL_INFL['d3'], NULL_INFL['d4']))
    a['ey'] = (a.q_mf_err_per_1e12p_nc * infl).clip(lower=0.005)
    return a


def pick(a, **kw):
    """Select usable sub-runs: keys camp, det, runs (list of int), vlo, vhi, drift (|drift_v - x| < 30), extra (callable)."""
    s = a[a.usable]
    if 'camp' in kw: s = s[s.campaign == kw['camp']]
    if 'det' in kw: s = s[s.det == kw['det']]
    if 'runs' in kw: s = s[s.n.isin(kw['runs'])]
    if 'drift' in kw and kw['drift'] is not None: s = s[(s.drift_v - kw['drift']).abs() < kw.get('dtol', 30)]
    if 'vlo' in kw: s = s[s.resist_v >= kw['vlo']]
    if 'vhi' in kw: s = s[s.resist_v <= kw['vhi']]
    if 'extra' in kw: s = s[kw['extra'](s)]
    return s.copy()


def fit(groups, v0, quad=False, slope=True):
    V = np.concatenate([g.resist_v.values for g in groups]); Y = np.concatenate([g.y.values for g in groups])
    E = np.concatenate([g.ey.values for g in groups]); G = np.concatenate([np.full(len(g), k) for k, g in enumerate(groups)])
    ng = len(groups); nl = (2 if quad else 1) if slope else 0
    if min(np.bincount(G, minlength=ng)) < 1 or len(V) < ng + nl + 1: return None
    dv = V - v0

    def model(p):
        ln = p[nl:][G]
        if nl >= 1: ln = ln + p[0] * dv
        if nl == 2: ln = ln + p[1] * dv ** 2 / 100
        return np.exp(np.clip(ln, -30, 30))

    def res(p):
        m = model(p); return (Y - m) / np.sqrt(E ** 2 + (SIG_INT * m) ** 2)
    p0 = np.r_[[0.04] if nl >= 1 else [], [0.0] if nl == 2 else [],
               [np.log(max(np.median(g.y.values), 0.05 * max(np.max(np.abs(g.y.values)), 1e-3))) for g in groups]]
    r = least_squares(res, p0, loss='soft_l1', f_scale=2.0)
    J = r.jac; chi2 = float(np.sum(r.fun ** 2)); dof = len(V) - len(p0)
    try: cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError: cov = np.linalg.pinv(J.T @ J)
    scale = max(1.0, np.sqrt(chi2 / dof)) if dof > 0 else 1.0
    cov = cov * scale ** 2
    return dict(p=r.x, cov=cov, nl=nl, a=r.x[nl:], acov=cov[nl:, nl:], slope=r.x[0] if nl else 0.0,
                dslope=np.sqrt(cov[0, 0]) if nl else 0.0, curv=r.x[1] if nl == 2 else 0.0, chi2=chi2, dof=dof, v0=v0, n=len(V))


def clusters(d, nmin=4):
    d = d.sort_values('t')
    if d.run.nunique() >= nmin: return list(d.groupby('run'))
    out = []
    for r, g in d.groupby('run', sort=False):
        for k in range(0, len(g), 6): out.append((f'{r}:{k}', g.iloc[k:k + 6]))
    return out


def boot(groups, v0, quad, slope, k, ref, nb=200, seed=11):
    rng = np.random.default_rng(seed)
    cl = [clusters(g) for g in groups]
    out = []
    for _ in range(nb):
        gb = [pd.concat([c[i][1] for i in rng.integers(0, len(c), len(c))]) for c in cl]
        f = fit(gb, v0, quad, slope)
        if f is not None: out.append(f['a'][k] - f['a'][ref])
    out = np.asarray(out)
    out = out[np.isfinite(out)]
    return float(1.4826 * np.median(np.abs(out - np.median(out)))) if out.size > 20 else np.nan


def v_measurable(g, nsig=2.0, frac=0.75, step=5.0):
    """Lowest resist HV above which the charge is measurable: at least `frac` of the 5-V bins at or above it have a
    median Q > nsig x median error (the top of a scan can be noisy, so not every bin is required)."""
    b = (g.resist_v / step).round() * step
    st = g.groupby(b).agg(q=('y', 'median'), e=('ey', 'median')).sort_index()
    ok = (st.q > nsig * st.e).values.astype(float)
    for j in range(len(ok)):
        if ok[j] and ok[j:].mean() >= frac: return float(st.index[j])
    return np.inf


def compare(groups, labels, v0=None, quad=None, slope=None, ref=0, gate=True):
    """groups: list of DataFrames (same chamber); returns list of dict rows (one per non-reference group) and the fit."""
    groups = [g for g in groups]
    lo = max(g.resist_v.min() for g in groups); hi = min(g.resist_v.max() for g in groups)
    vm = max(v_measurable(g) for g in groups) if gate else lo
    if hi < lo or vm > hi + 2.5:
        why = 'no overlap in resist HV' if hi < lo else f'no common voltage where all are measurable (needs >= {vm:.0f} V, overlap {lo:.0f}-{hi:.0f} V)'
        return [dict(cfg=labels[k], ref=labels[ref], status=why, overlap=f'{lo:.0f}-{hi:.0f}', v_measurable=vm,
                     n_pts='/'.join(str(len(g)) for g in groups)) for k in range(len(groups)) if k != ref], None
    lo = max(lo, vm - 2.5)
    groups = [g[(g.resist_v >= lo - 2) & (g.resist_v <= hi + 2)] for g in groups]
    V = np.concatenate([g.resist_v.values for g in groups])
    if v0 is None: v0 = 0.5 * (lo + hi) if hi >= lo else float(np.mean(V))
    if slope is None: slope = bool(np.ptp(V) >= 8)
    if quad is None: quad = slope and bool(np.ptp(V) > 45)
    f = fit(groups, v0, quad, slope)
    rows = []
    if f is None: return rows, None
    for k in range(len(groups)):
        if k == ref: continue
        dl = f['a'][k] - f['a'][ref]
        e = np.sqrt(max(f['acov'][k, k] + f['acov'][ref, ref] - 2 * f['acov'][k, ref], 0))
        eb = boot(groups, v0, quad, slope, k, ref)
        et = max(e, eb) if np.isfinite(eb) else e
        rows.append(dict(status='ok', cfg=labels[k], ref=labels[ref], ratio=float(np.exp(dl)), ln_ratio=dl, ln_err_fit=e, ln_err_boot=eb, ln_err=et,
                         v_eval=v0, overlap=f'{lo:.0f}-{hi:.0f}' if hi >= lo else f'NO OVERLAP (gap {lo-hi:.0f} V)',
                         slope_per_V=f['slope'], slope_err=f['dslope'], efold_V=1 / f['slope'] if f['slope'] > 0 else np.nan,
                         chi2_dof=f['chi2'] / max(f['dof'], 1), n_pts='/'.join(str(len(g)) for g in groups),
                         runs='/'.join(','.join(str(x) for x in sorted(g.n.unique())) for g in groups),
                         q_ref_at_v=float(np.exp(f['a'][ref])), q_cfg_at_v=float(np.exp(f['a'][k]))))
    return rows, f


COL = ['#1f4e79', '#c0504d', '#2e8b57', '#b8860b', '#7b3f99', '#4d4d4d']


def plot(groups, labels, f, title, fn, ylab='Q per 1e12 protons [nC] (matched filter)', ax=None, log=True):
    own = ax is None
    if own: fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for k, (g, l) in enumerate(zip(groups, labels)):
        ax.errorbar(g.resist_v, g.y, g.ey, fmt='o', ms=3.5, color=COL[k % 6], label=f'{l} (n={len(g)})', alpha=.85)
    if f is not None:
        vv = np.linspace(min(g.resist_v.min() for g in groups), max(g.resist_v.max() for g in groups), 60)
        for k in range(len(groups)):
            ax.plot(vv, np.exp(f['a'][k] + f['slope'] * (vv - f['v0']) + f['curv'] * (vv - f['v0']) ** 2 / 100), '-', color=COL[k % 6], lw=1.1)
        ax.axvline(f['v0'], color='grey', ls=':', lw=.8)
    if log:
        ax.set_yscale('symlog', linthresh=0.3)
    ax.set_xlabel('resist HV [V]'); ax.set_ylabel(ylab); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=7)
    ax.set_title(title, fontsize=9)
    if own:
        os.makedirs(L.OUTFIG, exist_ok=True); fig.tight_layout(); fig.savefig(os.path.join(L.OUTFIG, fn), dpi=130); plt.close(fig)
