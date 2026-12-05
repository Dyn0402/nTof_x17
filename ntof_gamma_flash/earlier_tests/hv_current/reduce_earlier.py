#!/usr/bin/env python3
"""reduce_earlier.py -- flash charge per beam pulse from the resist HV-supply current, for every sub-run of the
February (feb_beam) and May (may_beam) 2026 n_TOF tests.

Same method as ntof_gamma_flash/charge_configs/reduce_all.py (July):
    Q/pulse = (mean imon - baseline) / pulse rate,
pulses = bunches above 100e10 protons in the n_TOF bunch-intensity log (FTN.BCT.477), counted only within half a
sample period of a kept hv sample; samples more than 1 V from the modal resist setpoint are dropped.
Three charge estimators are stored:
  plain      mean - median                                    (July 'plain')
  detrended  mean - rolling (p20 + 0.84 sigma) baseline        (July corrected detrended estimator)
  gated      mean - mean of the 'quiet' samples (no logged pulse between t-QUIET_BEFORE and t+QUIET_AFTER); the readback
             responds to a pulse only at lags 0..3 s (kernel_fit.py, Feb crate), so the quiet samples are the beam-off
             level inside the same sub-run and no assumption on the median is needed (added here; see FINDINGS)
  mf         MATCHED FILTER (primary): imon(t) = b0 + b1 t + q * R(t), R(t) = sum_k w_k P(t - k), P = protons [1e12] logged in the
             1-s interval ending at t, w = the readback response to one pulse (kernel_fit.py; lags -1..3 s; CEA crate in Feb,
             n_TOF crate in May, the latter fitted on July data).  q is the charge per 1e12 protons directly; it uses every
             sample, needs no beam-off baseline, and is insensitive to a slow leakage drift.  Error: block bootstrap.
             Null test: the same fit with the pulse train shifted by MF_NULL_SHIFT s (must give 0).
  regress    slope of the 30-s binned current against the protons in each bin, within the sub-run
             (independent of where the baseline sits; it needs the proton rate to vary inside the sub-run,
             e.g. dedicated/parasitic mix or beam interruptions; error from the fit)
The detector -> channel map comes from each run's run_config.json (Feb: one chamber mx17_1, resist 2:0, drift 5:0;
May: mx17_3 = Det-3 resist 5:0 drift 9:0, mx17_4 = Det-4 resist 5:1 drift 9:1; run_72-74 put Det-3 on 5:1/9:1).
Output: results/flash_charge_earlier_subruns.csv (one row per sub-run x chamber).
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L

OUT = os.path.join(L.RES, 'flash_charge_earlier_subruns.csv')
BIN = 30.0
QUIET_BEFORE, QUIET_AFTER = 4.5, 1.5
# readback response templates (normalised, lags -1..10 s), fitted by deconvolution (kernel_fit.py, may_kernel in
# fine_timesync notes): the response to a pulse differs between crates AND between the May chambers:
#   CEA crate (Feb):     lags 0-3 s, peak at 1 s            (221 Feb sub-runs)
#   May Det-3 (5:0):     lags 1-6 s, peak at 1-2 s          (174 May sub-runs, 13-17 May)
#   May Det-4 (5:1):     slow, rises over 1-4 s and decays over > 30 s; the template keeps lags 0-10 s (the prompt part)
#   n_TOF crate in July: lags -1..2, peak at 0 s (for reference; NOT used for May: the May response is 1-2 s later)
KLAGS = np.arange(-1, 11)
TEMPLATE = {
    'CEA':   np.array([0.034, 0.166, 0.685, 0.288, 0.040, 0.015, 0.012, 0, 0, 0, 0, 0]),
    'mayD3': np.array([0, 0, 0.26, 0.28, 0.14, 0.07, 0.06, 0.06, 0, 0, 0, 0]),
    'mayD4': np.array([0.01, 0.01, 0.03, 0.05, 0.06, 0.06, 0.05, 0.04, 0.035, 0.03, 0.025, 0.02]),
    'nTOF':  np.array([0.097, 0.557, 0.310, 0.031, 0, 0, 0, 0, 0, 0, 0, 0]),
}
for _k in TEMPLATE: TEMPLATE[_k] = TEMPLATE[_k] / TEMPLATE[_k].sum()
MF_NULL_SHIFT = 31.7


def crate_of(camp, rc, det=None):
    # Feb CEA crate (192.168.10.199) for runs >= 17 (channels 2:0 / 1:1 / 5:0 of that crate); runs 14-16 n_TOF crate
    if camp == 'feb_beam': return 'CEA' if rc in ('2:0', '1:1') else 'nTOF'
    return 'mayD3' if det == 'mx17_3' else 'mayD4'


def mf_fit(t, i, PT, PV, w, shift=0.0, nb=200, seed=9):
    tt = np.round(t).astype(np.int64)
    t0, t1 = tt.min() - 10, tt.max() + 10
    grid = np.zeros(t1 - t0 + 1)
    a0, b0 = np.searchsorted(PT + shift, t0), np.searchsorted(PT + shift, t1)
    if b0 - a0 < 5: return np.nan, np.nan
    np.add.at(grid, np.ceil(PT[a0:b0] + shift).astype(np.int64) - t0, PV[a0:b0] / 100.0)
    R = sum(wk * grid[tt - t0 - k] for k, wk in zip(KLAGS, w))
    if np.std(R) <= 0: return np.nan, np.nan
    X = np.c_[np.ones(t.size), (t - t.mean()) / 3600.0, R]
    p, *_ = np.linalg.lstsq(X, i, rcond=None)
    rng = np.random.default_rng(seed); n = t.size; blk = 30; nbk = max(n // blk, 2); m = n // nbk * nbk
    Xb, yb = X[:m].reshape(nbk, -1, 3), i[:m].reshape(nbk, -1)
    qs = []
    for _ in range(nb):
        k = rng.integers(0, nbk, nbk)
        pp, *_ = np.linalg.lstsq(Xb[k].reshape(-1, 3), yb[k].ravel(), rcond=None); qs.append(pp[2])
    return p[2] * 1e3, float(np.std(qs, ddof=1)) * 1e3          # uA s per 1e12 p = uC -> nC


def block_err(x, fn, blk=30, nb=300, seed=5):
    rng = np.random.default_rng(seed)
    n = x.size; nbk = max(n // blk, 2); m = n // nbk * nbk
    xb = x[:m].reshape(nbk, -1)
    idx = rng.integers(0, nbk, size=(nb, nbk))
    s = xb[idx].reshape(nb, -1)
    return float(np.std([fn(r) for r in s], ddof=1))


def gated_err(i, quiet, blk=30, nb=300, seed=7):
    """Block bootstrap (30-sample blocks, readback correlated over ~1-3 s) of mean(i) - mean(i[quiet])."""
    rng = np.random.default_rng(seed)
    n = i.size; nbk = max(n // blk, 2); m = n // nbk * nbk
    ib, qb = i[:m].reshape(nbk, -1), quiet[:m].reshape(nbk, -1)
    out = []
    for _ in range(nb):
        k = rng.integers(0, nbk, nbk)
        x, q = ib[k].ravel(), qb[k].ravel()
        if q.sum() > 2: out.append(x.mean() - x[q].mean())
    return float(np.std(out, ddof=1)) if len(out) > 20 else np.nan


def rolling_baseline(i, win=241):
    n = i.size; h = win // 2
    idx = np.arange(0, n, 16); o = np.empty(idx.size)
    for m, k in enumerate(idx):
        a, b = max(0, k - h), min(n, k + h + 1)
        p20, p5 = np.percentile(i[a:b], [20, 5])
        o[m] = p20 + 0.8416 * (p20 - p5) / 0.8033
    return np.interp(np.arange(n), idx, o)


def regress(tk, i, pt, pv):
    """Binned regression I_bin = a + k * (protons in bin [e10]) / BIN.  k [uA s / e10] -> Q per e10 = k * 1e-6 C.
    Returns Q per 1e12 protons [nC] and its error, and the rms spread of the protons per bin (lever arm)."""
    e = np.arange(tk[0], tk[-1] + 1e-6, BIN)
    if e.size < 5: return np.nan, np.nan, np.nan
    n = np.histogram(tk, e)[0]
    ib = np.histogram(tk, e, weights=i)[0] / np.maximum(n, 1)
    pb = np.histogram(pt, e, weights=pv)[0] / BIN          # e10 per s
    ok = n >= 0.6 * BIN / max(np.median(np.diff(tk)), 0.5)
    if ok.sum() < 5 or np.std(pb[ok]) <= 0: return np.nan, np.nan, np.nan
    X = np.c_[np.ones(ok.sum()), pb[ok]]; y = ib[ok]
    p, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = ok.sum() - 2
    s2 = float(np.sum((y - X @ p) ** 2) / max(dof, 1))
    cov = s2 * np.linalg.inv(X.T @ X)
    k, ek = p[1], np.sqrt(cov[1, 1])
    # k [uA per (e10/s)] = 1e-6 C per e10  -> per 1e12 protons: x100 ; in nC: x1e9
    return k * 1e-6 * 100 * 1e9, ek * 1e-6 * 100 * 1e9, float(np.std(pb[ok]))


def reduce_subrun(camp, run, sub, chans, PT, PV, cover):
    d = L.read_hv(f'{L.HVROOT}/{camp}/{run}/{sub}/hv_monitor.csv')
    t = d['t']
    if t.size < 20: return []
    dtp = (t[-1] - t[0]) / max(t.size - 1, 1)
    out = []
    for det, (rc, dc) in chans.items():
        ich, vch = rc + ' imon', rc + ' vmon'
        if ich not in d or vch not in d: continue
        fin = np.isfinite(d[ich]) & np.isfinite(d[vch])
        if fin.sum() < 20: continue
        vv = np.round(d[vch][fin])
        vals, cnts = np.unique(vv, return_counts=True)
        v_set = float(np.median(d[vch][fin][np.abs(vv - vals[np.argmax(cnts)]) <= 1]))
        keep = fin & (np.abs(d[vch] - v_set) < 1.0)
        if keep.sum() < 20: continue
        i = d[ich][keep]; tk = t[keep]
        covered = bool(tk[0] >= cover[0] and tk[-1] <= cover[1])
        pa = np.searchsorted(PT, tk[0] - 0.6); pb = np.searchsorted(PT, tk[-1] + 0.6)
        pt, pv = PT[pa:pb], PV[pa:pb]
        if pt.size:
            j = np.clip(np.searchsorted(tk, pt), 1, tk.size - 1)
            near = np.minimum(np.abs(tk[j] - pt), np.abs(tk[j - 1] - pt))
            ok = near <= max(0.6, 0.6 * dtp)
            pt, pv = pt[ok], pv[ok]
        npul = int(pt.size); dur = keep.sum() * dtp
        rate = npul / dur
        mean_e10 = float(pv.mean()) if npul else np.nan
        med, mean = float(np.median(i)), float(i.mean())
        base = rolling_baseline(i)
        di_p, di_r = mean - med, float((i - base).mean())
        e_p = block_err(i, lambda r: r.mean() - np.median(r))
        e_r = block_err(i - base, np.mean)
        qreg, eqreg, lever = regress(tk, i, pt, pv)
        w = TEMPLATE[crate_of(camp, rc, det)]
        qmf, eqmf = mf_fit(tk, i, PT, PV, w) if npul >= 5 else (np.nan, np.nan)
        qnull, eqnull = mf_fit(tk, i, PT, PV, w, shift=MF_NULL_SHIFT) if npul >= 5 else (np.nan, np.nan)
        u2n = lambda x: x * 1e-6 / rate * 1e9 if rate > 0 else np.nan
        p_e12 = mean_e10 / 100.0 if np.isfinite(mean_e10) else np.nan
        # gated estimator: quiet samples have no pulse (any logged bunch > 100e10) in [t - QUIET_BEFORE, t + QUIET_AFTER]
        pall = PT[np.searchsorted(PT, tk[0] - 10):np.searchsorted(PT, tk[-1] + 10)]
        jq = np.searchsorted(pall, tk - QUIET_BEFORE)
        nxt = np.where(jq < pall.size, pall[np.minimum(jq, pall.size - 1)], np.inf) if pall.size else np.full(tk.size, np.inf)
        quiet = nxt > tk + QUIET_AFTER
        nq = int(quiet.sum())
        if nq >= 10 and nq < i.size:
            di_g = float(i.mean() - i[quiet].mean())
            e_g = gated_err(i, quiet)
        else:
            di_g, e_g = np.nan, np.nan
        u2n = lambda x: x * 1e-6 / rate * 1e9 if rate > 0 else np.nan
        dvals = np.unique(np.round(np.diff(np.unique(i)), 6))
        step = float(dvals[dvals > 0].min()) if (dvals > 0).any() else np.nan
        flags = []
        if not covered: flags.append('no_beam_log')
        if rate < 0.02 or npul < 5: flags.append('beam_off')
        elif npul < 30: flags.append('few_pulses')
        if keep.sum() < 0.9 * fin.sum(): flags.append('hv_ramp')
        if v_set < 50: flags.append('hv_off')
        drift_bias = float(np.mean(base) - np.median(base))
        if abs(drift_bias) > max(0.2 * abs(di_p), 3 * e_p) and rate > 0.02: flags.append('leak_drift')
        p_e12 = mean_e10 / 100.0 if np.isfinite(mean_e10) else np.nan
        row = dict(campaign=camp, run=run, n=L.run_num(run), subrun=sub, det=det, t_start=tk[0],
                   date=pd.Timestamp(tk[0], unit='s', tz='UTC').tz_convert('Europe/Paris').strftime('%Y-%m-%d %H:%M:%S'),
                   resist_v=v_set, drift_v=float(np.nanmedian(d[dc + ' vmon'])) if dc and dc + ' vmon' in d else np.nan,
                   drift_i_ua=float(np.nanmedian(d[dc + ' imon'])) if dc and dc + ' imon' in d else np.nan,
                   n_samples=int(keep.sum()), dt_sample=dtp, dur_s=dur, n_pulses=npul, pulse_rate_hz=rate,
                   mean_e10_per_pulse=mean_e10, leak_ua=med, imon_step_ua=step, imon_sd_ua=float(np.std(i)),
                   crate=crate_of(camp, rc, det), q_mf_per_1e12p_nc=qmf, q_mf_err_per_1e12p_nc=eqmf,
                   q_mf_nc=qmf * p_e12 if p_e12 else np.nan, q_mf_err_nc=eqmf * p_e12 if p_e12 else np.nan,
                   q_mfnull_per_1e12p_nc=qnull, q_mfnull_err_per_1e12p_nc=eqnull,
                   n_quiet=nq, di_gated_ua=di_g, di_gated_err_ua=e_g,
                   q_gated_nc=u2n(di_g), q_gated_err_nc=u2n(e_g),
                   q_gated_per_1e12p_nc=u2n(di_g) / p_e12 if p_e12 else np.nan,
                   q_gated_err_per_1e12p_nc=u2n(e_g) / p_e12 if p_e12 else np.nan,
                   di_plain_ua=di_p, di_plain_err_ua=e_p, di_detr_ua=di_r, di_detr_err_ua=e_r, drift_bias_ua=drift_bias,
                   q_plain_nc=u2n(di_p), q_plain_err_nc=u2n(e_p), q_detr_nc=u2n(di_r), q_detr_err_nc=u2n(e_r),
                   q_reg_per_1e12p_nc=qreg, q_reg_err_per_1e12p_nc=eqreg, reg_lever_e10_per_s=lever,
                   q_plain_per_1e12p_nc=u2n(di_p) / p_e12 if p_e12 else np.nan,
                   q_detr_per_1e12p_nc=u2n(di_r) / p_e12 if p_e12 else np.nan,
                   p_e12_per_pulse=p_e12, flags='|'.join(flags))
        out.append(row)
    return out


def main():
    rows = []
    camps = sys.argv[1:] or ['feb_beam', 'may_beam']
    for camp in camps:
        PT, PV, cover = L.load_pulses(camp)
        for run in L.all_runs(camp):
            cfg = L.run_config(camp, run)
            ch = L.det_channels(cfg)
            if not ch: print('no channels', camp, run); continue
            for sub in L.subruns(camp, run):
                for r in reduce_subrun(camp, run, sub, ch, PT, PV, cover):
                    r['gas_cfg'] = cfg.get('gas'); r['target_cfg'] = cfg.get('target_type')
                    rows.append(r)
            print(camp, run, len(rows), flush=True)
    df = pd.DataFrame(rows)
    if sys.argv[1:] and os.path.exists(OUT):       # re-reduce only the named campaigns, keep the others
        old = pd.read_csv(OUT); df = pd.concat([old[~old.campaign.isin(camps)], df], ignore_index=True)
    df.to_csv(OUT, index=False)
    print('wrote', OUT, len(df))


if __name__ == '__main__':
    main()
