#!/usr/bin/env python3
"""reduce_all.py -- charge per beam pulse for EVERY sub-run with an hv_monitor.csv.

Uses ntof_july_analysis/flash_charge/charge_lib.py (reader, constants) and imon_response.rolling_baseline
(leakage-detrended estimator).  Extends the per-sub-run reduction with
  * per-detector pulse counting restricted to the samples actually kept (HV ramps excluded),
  * mean protons per pulse (so Q can be quoted per 1e12 protons),
  * a block bootstrap error (the readback is smoothed over ~1 s, so neighbouring samples are correlated),
  * leakage / drift / pulse-count quality flags,
  * run metadata (gas, target, filter, trigger mode, date) with documented overrides.
Output: results/flash_charge_all_subruns.csv
"""
import csv, glob, json, os, re, sys, datetime as dt
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FC = os.path.join(HERE, '..', '..', 'ntof_july_analysis', 'flash_charge')
sys.path.insert(0, os.path.abspath(FC))
import charge_lib as C


def rolling_baseline(i, win=241, q=20.0, q2=5.0):
    """Leakage baseline that follows drift AND is unbiased on noisy channels.

    imon_response.rolling_baseline takes the rolling 20th percentile, which sits 0.84 sigma_noise below the true
    baseline.  On a quiet channel that is nothing; on a leaky one (sigma 0.01-0.04 uA) it adds 0.01-0.03 uA = 20-100 %
    of the signal at 0.25 Hz.  Beam-off check (1204 sub-run x chamber, results/null_test_beamoff.csv): the old
    estimator returns +0.020 uA at 0.3-1 uA leakage, this one +0.003 +- 0.004.  Here sigma is read from the lower
    tail (p20 - p5)/0.8033 (a Gaussian has z = -0.8416 and -1.6449 there; the beam excess lies above the baseline),
    and the baseline centre is p20 + 0.8416 sigma.
    """
    n = i.size; h = win // 2
    idx = np.arange(0, n, 16); o = np.empty(idx.size)
    for m, k in enumerate(idx):
        a, b = max(0, k - h), min(n, k + h + 1)
        p20, p5 = np.percentile(i[a:b], [q, q2])
        o[m] = p20 + 0.8416 * (p20 - p5) / 0.8033
    return np.interp(np.arange(n), idx, o)

HVDIR = '/media/ucla/work/nTof_x17/gamma_flash/hvmon'
CFG = '/media/dylan/data/x17/beam_july/runs'
INT = '/media/dylan/data/x17/beam_july/slow_control/beam_intensity'
OUT = os.path.join(HERE, 'results', 'flash_charge_all_subruns.csv')

# --- beam pulses -------------------------------------------------------------
def load_pulses():
    ts, val = [], []
    for p in sorted(glob.glob(os.path.join(INT, 'beam_intensity_2026-*.csv'))):
        for r in csv.DictReader(open(p)):
            try:
                v = float(r['intensity_e10']); t = float(r['unix_ts'])
            except (KeyError, ValueError):
                continue
            if v > C.PULSE_E10_MIN:
                ts.append(t); val.append(v)
    o = np.argsort(ts)
    return np.asarray(ts)[o], np.asarray(val)[o]
PT, PV = load_pulses()

# --- metadata ----------------------------------------------------------------
LEAD_REMOVAL = dt.datetime(2026, 8, 4, 8, 45).timestamp()   # run_132 operator-killed 08:44 for the access

def target_of(n, cfg):
    t = cfg.get('target_type')
    if 25 <= n <= 37: return 'Marex'
    if 1 <= n <= 24: return 'none'
    if n in (38, 39, 40): return 'B4C2.5'      # run_38 config still says Marex (ntof_b4c_target/README)
    return t or '?'

def trig_mode(s):
    s = (s or '').lower()
    if 'ps pickup' in s and 'external' not in s: return 'ps_pickup'
    if 'self-trigger' in s: return 'self'
    if 'beam-off' in s or 'beam off' in s: return 'beam_off_cosmic'
    if 'random' in s and 'flash' in s: return 'flash+random'
    if 'flash' in s and 'scint' not in s: return 'flash'
    if 'scint' in s or 'singles' in s or 'doubles' in s: return 'scint'
    return 'other'

def meta(run):
    m = re.match(r'run_(\d+)', run); n = int(m.group(1))
    try: cfg = json.load(open(f'{CFG}/{run}/run_config.json'))
    except Exception: cfg = {}
    return dict(gas=(cfg.get('gas') or '?').replace(',', ' '), target=target_of(n, cfg),
                beam_filter=cfg.get('beam_filter') or 'none', trigger_mode=trig_mode(cfg.get('trigger')),
                cfg_target=cfg.get('target_type', '?'))

# --- reduction ---------------------------------------------------------------
def block_boot(x, blk=30, nb=300, seed=3):
    """1 sigma of mean(x) with block resampling; x is 1-D."""
    rng = np.random.default_rng(seed)
    n = x.size; nbk = max(n // blk, 2)
    m = n // nbk * nbk
    xb = x[:m].reshape(nbk, -1)
    idx = rng.integers(0, nbk, size=(nb, nbk))
    return float(np.std(xb[idx].mean(axis=(1, 2)), ddof=1))

def block_boot_plain(i, blk=30, nb=300, seed=5):
    rng = np.random.default_rng(seed)
    n = i.size; nbk = max(n // blk, 2); m = n // nbk * nbk
    xb = i[:m].reshape(nbk, -1)
    idx = rng.integers(0, nbk, size=(nb, nbk))
    s = xb[idx].reshape(nb, -1)
    return float(np.std(s.mean(axis=1) - np.median(s, axis=1), ddof=1))

def reduce_subrun(run, sub, path):
    d = C.read_hv_monitor(path)
    t = d['t']
    if t.size < 20: return []
    o = np.argsort(t); 
    dtp = (t[-1] - t[0]) / max(t.size - 1, 1)
    out = []
    for det in 'ABCD':
        ich, vch = C.RESIST_CH[det] + ' imon', C.RESIST_CH[det] + ' vmon'
        dch = C.DRIFT_CH[det] + ' vmon'
        if ich not in d or vch not in d: continue
        fin = np.isfinite(d[ich]) & np.isfinite(d[vch])
        if fin.sum() < 20: continue
        v_set = float(np.median(d[vch][fin]))
        keep = fin & (np.abs(d[vch] - v_set) < 1.0)
        if keep.sum() < 20: continue
        i = d[ich][keep]; tk = t[keep]
        # pulses attributed to kept samples: within half a sample period of one
        pa = np.searchsorted(PT, tk[0] - 0.6); pb = np.searchsorted(PT, tk[-1] + 0.6)
        pt, pv = PT[pa:pb], PV[pa:pb]
        if pt.size:
            j = np.clip(np.searchsorted(tk, pt), 1, tk.size - 1)
            near = np.minimum(np.abs(tk[j] - pt), np.abs(tk[j - 1] - pt))
            ok = near <= 0.6
            pt, pv = pt[ok], pv[ok]
        npul = int(pt.size)
        dur = keep.sum() * dtp
        rate = npul / dur
        mean_e10 = float(pv.mean()) if npul else np.nan
        med = float(np.median(i)); mean = float(i.mean())
        di = mean - med
        base = rolling_baseline(i)
        ex = i - base
        di_r = float(ex.mean())
        e_plain = block_boot_plain(i); e_r = block_boot(ex)
        drift_bias = float(np.mean(base) - np.median(base))     # what drift adds to mean-median
        base_range = float(np.percentile(base, 95) - np.percentile(base, 5))
        u2n = lambda x: x * 1e-6 / rate * 1e9 if rate > 0 else np.nan   # uA -> nC per pulse
        qp, qr = u2n(di), u2n(di_r)
        flags = []
        if rate < 0.02 or npul < 5: flags.append('beam_off')
        elif npul < 30: flags.append('few_pulses')
        if med >= C.MAX_LEAK_UA: flags.append('leak_high')
        if abs(drift_bias) > max(0.2 * abs(di), 3 * e_plain) and rate > 0.02: flags.append('leak_drift')
        if keep.sum() < 0.9 * fin.sum(): flags.append('hv_ramp')
        if rate >= 0.02 and np.isfinite(qp) and np.isfinite(qr) and abs(qp - qr) > max(0.25 * abs(qr), 3 * max(u2n(e_plain), u2n(e_r))):
            flags.append('est_disagree')
        use_detr = ('leak_high' in flags) or ('leak_drift' in flags)
        q_use = qr if use_detr else qp
        e_use = u2n(e_r if use_detr else e_plain)
        # quality: bad (no usable number), noisy (< 3 sigma or > 30 % error), detrended (leaky channel, detrended
        # estimator), ok (clean channel, plain estimator).  est_disagree on a leaky channel is expected (the plain
        # estimator is the biased one there); on a clean channel it makes the point bad.
        snr_ok = bool(np.isfinite(q_use) and np.isfinite(e_use) and q_use > 3 * e_use and e_use < 0.3 * q_use)
        if any(f in flags for f in ('beam_off', 'few_pulses', 'hv_ramp')): qual = 'bad'
        elif use_detr: qual = 'detrended' if snr_ok else 'noisy'
        elif 'est_disagree' in flags: qual = 'bad'
        else: qual = 'ok' if snr_ok else 'noisy'
        p_e12 = mean_e10 / 100.0 if np.isfinite(mean_e10) else np.nan     # 1e10 units -> 1e12
        out.append(dict(
            run=run, subrun=sub, det=det, t_start=t[0], date=dt.datetime.fromtimestamp(t[0]).strftime('%Y-%m-%d %H:%M:%S'),
            resist_v=v_set, drift_v=float(np.median(d[dch][np.isfinite(d[dch])])) if dch in d else np.nan,
            n_samples=int(keep.sum()), dur_s=dur, n_pulses=npul, pulse_rate_hz=rate, mean_e10_per_pulse=mean_e10,
            leak_ua=med, di_plain_ua=di, di_detr_ua=di_r, base_range_ua=base_range, drift_bias_ua=drift_bias,
            q_plain_nc=qp, q_plain_err_nc=u2n(e_plain), q_detr_nc=qr, q_detr_err_nc=u2n(e_r),
            q_use_nc=q_use, q_use_err_nc=e_use, estimator='detrended' if use_detr else 'plain',
            q_per_1e12p_nc=q_use / p_e12 if p_e12 else np.nan, q_per_1e12p_err_nc=e_use / p_e12 if p_e12 else np.nan,
            flags='|'.join(flags), quality=qual))
    return out

def main():
    rows = []
    runs = sorted(os.listdir(HVDIR), key=lambda r: (int(re.match(r'run_(\d+)', r).group(1)), r))
    for run in runs:
        mt = meta(run)
        for sub in sorted(os.listdir(f'{HVDIR}/{run}')):
            p = f'{HVDIR}/{run}/{sub}/hv_monitor.csv'
            if not os.path.exists(p): continue
            for r in reduce_subrun(run, sub, p):
                r.update(mt)
                r['lead_shield'] = 'pre' if r['t_start'] < LEAD_REMOVAL else 'post'
                rows.append(r)
        print(run, len(rows), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    flds = list(rows[0].keys())
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=flds); w.writeheader(); w.writerows(rows)
    print('wrote', OUT, len(rows))

if __name__ == '__main__':
    main()
