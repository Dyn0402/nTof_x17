"""analyse.py -- absolute gas gain of chambers A, C, D from the raw-waveform charge of run_149 cosmic tracks.

Inputs: the per-event caches of extract.py, the noise maps, the Heed scan (heed/run_heed.sh output).
Steps, per chamber:
  1. Charge per view = sum over the strips within m mm of the track extent of (area - chip common-mode area),
     m = 5 mm (2, 3, 10, 15 as checks). Bad channels (noise > 3x or < 0.4x the FEU median) are replaced by the
     mean of their nearest good neighbours. Events with a saturated channel in the region, or a region chip
     without a common-mode estimate, are counted and dropped (and the effect of dropping them is reported).
  2. Residual baseline: mean per-strip charge 6-14 mm outside the track (strips that are neither in the region
     nor in the common-mode set) x the number of region strips; applied as a correction, +-100 % systematic.
  3. Record window: summed (x + y) waveforms aligned on the pass-1 t0 give the mean column response M(tau) in
     60 ns bins. For C and D the end of M lies past the record, so its falling edge is completed with A's,
     scaled to the plateau and shifted to match. Each event's window fraction f = sum over its 20 sample times
     of M(t_i - t0) / sum of M; Q_total = Q_window / f.
  4. ADC -> fC: area[ADC*sample] x 60 ns / (ADC_PER_FC x 306.1 ns) on the 600 fC range (ADC_PER_FC = 4096/600).
  5. Electrons on the readout / IMAGING (0.85) = avalanche electrons; divided by the Heed primary electrons for the
     event's path (gap / cos theta) -> gain. Mean and median are compared with Heed's mean and median.
Writes results/gain_summary.csv, results/gain_summary.json, results/qtotal_conversion.csv and figures in
$WORK_DATA/nTof_x17/gamma_flash/out/abs_gain/.

    ../../.venv/bin/python analyse.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ag_io as io

ADC_PER_FC = 4096.0 / 600.0
AREA_NS = 306.149
E_PER_FC = 6241.5
IMAGING = 0.85
GAP = {'A': 28.4, 'C': 28.7, 'D': 29.7}
HV = {'A': 540, 'C': 525, 'D': 520}
MARGINS = (2, 3, 5, 10, 15)
M0 = 5
HEED_DIR = os.path.join(io.data_root(), 'heed')
CACHE = os.path.join(io.data_root(), 'cache')
P = io.strip_positions()
CHIP = np.arange(512) // 64


def noise_map(sub, k, feu):
    z = np.load(os.path.join(CACHE, 'noise', f'{sub}_{k:03d}_feu{feu}.npz'))
    n = z['noise']
    med = np.median(n)
    bad = (n > 3 * med) | (n < 0.4 * med)
    return n, bad


def fill_bad(a, pos, bad):
    """Replace bad channels' values by the mean of the nearest good neighbour on each side (in position)."""
    a = a.copy()
    o = np.argsort(pos)
    ao, bo = a[o], bad[o]
    good = np.flatnonzero(~bo)
    for j in np.flatnonzero(bo):
        lft = good[good < j]
        rgt = good[good > j]
        v = [ao[lft[-1]]] if len(lft) and j - lft[-1] <= 3 else []
        v += [ao[rgt[0]]] if len(rgt) and rgt[0] - j <= 3 else []
        ao[j] = np.mean(v) if v else 0.0
    a[o] = ao
    return a


def view_charges(r, v, feu, bad):
    pos = P[feu]
    cm = np.asarray(r[f'{v}_cm'], float).reshape(8, 20)
    cm_area = np.nansum(cm, axis=1)
    cm_ok = ~np.isnan(cm[:, 0])
    a = np.asarray(r[f'{v}_area'], float) - cm_area[CHIP]
    a = fill_bad(a, pos, bad)
    lo, hi = r[f'{v}_lo'], r[f'{v}_hi']
    out = {}
    for m in MARGINS:
        reg = (pos >= lo - m) & (pos <= hi + m)
        out[f'q{m}'] = a[reg].sum()
        out[f'n{m}'] = reg.sum()
    reg = (pos >= lo - M0) & (pos <= hi + M0)
    band = (((pos >= lo - 14) & (pos < lo - 6)) | ((pos > hi + 6) & (pos <= hi + 14))) & ~bad
    out['band_mean'] = a[band].mean() if band.any() else np.nan
    out['cm_missing'] = bool((~cm_ok[np.unique(CHIP[reg])]).any())
    sat = np.asarray(r[f'{v}_sat'], int)
    out['sat'] = bool(len(sat) and np.any(reg[sat] & ~bad[sat]))
    out['nbad'] = int((reg & bad).sum())
    pk = np.asarray(r[f'{v}_peak'], float)          # peak of the pedestal-only waveform (no CM), per strip
    out['peaksum'] = pk[reg & ~bad].sum()
    # CM-corrected summed waveform over the m=10 region
    reg10 = (pos >= lo - 10) & (pos <= hi + 10)
    nper = np.bincount(CHIP[reg10], minlength=8)
    out['wf'] = np.asarray(r[f'{v}_wf10'], float) - (nper[:, None] * np.where(np.isnan(cm), 0, cm)).sum(0)
    return out


def load_arm(arm):
    fs = sorted(glob.glob(os.path.join(CACHE, f'evt_*_{arm}.parquet')))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    fx, fy = io.FEUS[arm]
    rows, wfs = [], []
    nm = {}
    for _, r in df.iterrows():
        key = (r['sub'], int(r['k']))
        if key not in nm:
            nm[key] = (noise_map(*key, fx)[1], noise_map(*key, fy)[1])
        bx, by = nm[key]
        cx = view_charges(r, 'x', fx, bx)
        cy = view_charges(r, 'y', fy, by)
        rec = {c: r[c] for c in ('sub', 'k', 'event_id', 'tanx', 'tany', 'x_tan_theta', 'y_tan_theta', 'q_total',
                                 'x_q_sum', 'y_q_sum', 'x_t0', 'y_t0', 'v_drift_um_ns', 'v_t', 'd_x', 'd_y', 'd_z',
                                 'chi2dof_x', 'chi2dof_y', 'drift_railed')}
        for v, c in (('x', cx), ('y', cy)):
            for kk, val in c.items():
                if kk != 'wf':
                    rec[f'{v}_{kk}'] = val
        rows.append(rec)
        wfs.append(cx['wf'] + cy['wf'])
    return pd.DataFrame(rows), np.array(wfs)


def stack_template(W, t0, bins=np.arange(-300, 2400, 60.0)):
    s = np.zeros(len(bins) - 1)
    n = np.zeros(len(bins) - 1)
    for y, t in zip(W, t0):
        tau = np.arange(20) * 60.0 - t
        b = np.digitize(tau, bins) - 1
        ok = (b >= 0) & (b < len(s))
        np.add.at(s, b[ok], y[ok])
        np.add.at(n, b[ok], 1)
    c = 0.5 * (bins[1:] + bins[:-1])
    return c, np.where(n > 0, s / np.maximum(n, 1), np.nan), n


def complete_tail(c, m, n, ref_c, ref_m, nmin=30):
    """Complete m past its last well-populated bin with the reference falling edge (A), scaled to m's plateau and
    shifted so that the reference crosses m's last good value at the same relative level."""
    good = (n >= nmin) & np.isfinite(m)
    last = np.flatnonzero(good)[-1]
    plateau = np.nanmedian(m[good][np.argsort(m[good])[-6:]])
    rp = np.nanmedian(ref_m[np.argsort(np.nan_to_num(ref_m))[-6:]])
    rel = m[last] / plateau
    # reference falling edge: first tau after the reference peak where ref/rp drops below rel
    ipk = int(np.nanargmax(ref_m))
    fall = np.flatnonzero((ref_m[ipk:] / rp) < rel)
    if not len(fall):
        return m.copy(), 0.0
    j = ipk + fall[0]
    # interpolate the crossing time in the reference
    y0, y1 = ref_m[j - 1] / rp, ref_m[j] / rp
    tcross = ref_c[j - 1] + (y0 - rel) / (y0 - y1) * (ref_c[j] - ref_c[j - 1])
    shift = c[last] - tcross
    out = m.copy()
    ext = np.interp(c - shift, ref_c, np.nan_to_num(ref_m) / rp, right=0.0) * plateau
    out[last + 1:] = ext[last + 1:]
    out[c < c[np.flatnonzero(good)[0]]] = 0.0
    added = float(np.nansum(out[last + 1:]))
    return out, added / float(np.nansum(out))


def window_fraction(c, M, t0):
    tot = np.nansum(M)
    return np.array([np.interp(np.arange(20) * 60.0 - t, c, np.nan_to_num(M), left=0, right=0).sum() / tot
                     for t in t0])


def heed_table():
    rows = []
    for f in sorted(glob.glob(os.path.join(HEED_DIR, 'heed_p*_th*.txt'))):
        name = os.path.basename(f)[:-4]
        if 'P1013' in name:
            continue
        p = float(name.split('_p')[1].split('_th')[0])
        th = float(name.split('_th')[1])
        d = np.loadtxt(f)
        ne = d[:, 1]
        rows.append(dict(p_GeV=p, theta=th, mean=ne.mean(), median=np.median(ne), mpv=_mpv(ne),
                         trunc70=np.sort(ne)[:int(0.7 * len(ne))].mean(), n=len(ne)))
    return pd.DataFrame(rows).sort_values(['theta', 'p_GeV'])


def _mpv(x):
    h, e = np.histogram(x, bins=np.arange(0, np.percentile(x, 90), 4))
    i = np.argmax(np.convolve(h, np.ones(5) / 5, mode='same'))
    return 0.5 * (e[i] + e[i + 1])


def main():
    out = io.out_root()
    res = io.results_dir()
    heed = heed_table()
    heed.to_csv(os.path.join(res, 'heed_scan.csv'), index=False)
    h0 = heed[heed.theta == 0].set_index('p_GeV')
    print(h0.round(1).to_string())
    # primary electrons per mm of path at normal incidence (gap 28.4 mm): central = the 1-10 GeV average
    # (horizontal cosmic muons), range = minimum ionising (0.5 GeV) to 10 GeV
    per_mm = {q: h0[q] / 28.4 for q in ('mean', 'median', 'trunc70', 'mpv')}
    cen = {q: float(per_mm[q].loc[[1.0, 2.0, 4.0, 10.0]].mean()) for q in per_mm}
    lo = {q: float(per_mm[q].loc[0.5]) for q in per_mm}
    hi = {q: float(per_mm[q].loc[10.0]) for q in per_mm}
    print('Heed per mm central', cen, 'min', lo, '10 GeV', hi)

    data = {}
    for arm in ('A', 'C', 'D'):
        df, W = load_arm(arm)
        data[arm] = (df, W)
    # window templates
    tmpl = {}
    for arm in ('A', 'C', 'D'):
        df, W = data[arm]
        t0 = 0.5 * (df.x_t0 + df.y_t0).values
        c, m, n = stack_template(W, t0)
        tmpl[arm] = (c, m, n)
    cA, mA, nA = tmpl['A']
    summary, conv = [], []
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, arm in zip(axs, ('A', 'C', 'D')):
        c, m, n = tmpl[arm]
        mc, added = complete_tail(c, m, n, cA, mA)
        tmpl[arm] = (c, m, n, mc, added)
        ax.plot(c, m, 'o', ms=3, label='stack (pass-1 t0)')
        ax.plot(c, mc, '-', lw=1, label=f'completed (+{100 * added:.1f} %)')
        ax.axvline(1140 + 50, color='0.6', ls=':')
        ax.set_title(f'{arm}: mean x+y column response')
        ax.set_xlabel('time after pass-1 t0 (ns)')
        ax.legend(fontsize=7)
    axs[0].set_ylabel('ADC (sum over strips)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'window_template.png'), dpi=130)
    plt.close(fig)

    figq, axq = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, arm in zip(axq, ('A', 'C', 'D')):
        df, W = data[arm]
        c, m, n, mc, added = tmpl[arm]
        t0 = 0.5 * (df.x_t0 + df.y_t0).values
        df['fwin'] = window_fraction(c, mc, t0)
        df['fwin_nocomplete'] = window_fraction(c, np.where(np.isfinite(m), m, 0), t0)
        bandcorr = (df.x_band_mean.fillna(0) * df[f'x_n{M0}'] + df.y_band_mean.fillna(0) * df[f'y_n{M0}'])
        df['bandcorr'] = bandcorr
        df['Qwin'] = df[f'x_q{M0}'] + df[f'y_q{M0}']
        df['Q'] = (df.Qwin - bandcorr) / df.fwin
        tx = df.tanx.where(np.isfinite(df.tanx), df.x_tan_theta)
        ty = df.tany.where(np.isfinite(df.tany), df.y_tan_theta)
        df['cos'] = 1.0 / np.sqrt(1 + tx ** 2 + ty ** 2)
        df['fC'] = df.Q * 60.0 / (ADC_PER_FC * AREA_NS)
        df['fC_perp'] = df.fC * df['cos'] * (28.4 / GAP[arm])      # normalised to 28.4 mm at normal incidence
        ok = ~(df.x_sat | df.y_sat | df.x_cm_missing | df.y_cm_missing) & np.isfinite(df.cos)
        d = df[ok]
        # outlier guard: drop events whose window fraction is < 0.6 (t0 outliers)
        d = d[d.fwin > 0.6]
        n_all, n_ok = len(df), len(d)
        sat_frac = float((df.x_sat | df.y_sat).mean())
        mean_perp, med_perp = d.fC_perp.mean(), d.fC_perp.median()
        tr70 = np.sort(d.fC_perp.values)[:int(0.7 * len(d))].mean()
        se = d.fC_perp.std() / np.sqrt(len(d))
        rec = dict(arm=arm, hv_resist=HV[arm], gap_mm=GAP[arm], n_events=n_all, n_used=n_ok,
                   saturated_frac=sat_frac, cm_missing_frac=float((df.x_cm_missing | df.y_cm_missing).mean()),
                   fwin_mean=float(d.fwin.mean()), fwin_p05=float(d.fwin.quantile(0.05)),
                   tail_added_frac=added, band_corr_frac=float(d.bandcorr.sum() / d.Qwin.sum()),
                   cos_mean=float(d.cos.mean()),
                   Qwin_mean_adcs=float(d.Qwin.mean()), Q_mean_adcs=float(d.Q.mean()),
                   x_over_y=float(d[f'x_q{M0}'].sum() / d[f'y_q{M0}'].sum()),
                   fC_mean=float(d.fC.mean()), fC_perp_mean=float(mean_perp), fC_perp_mean_se=float(se),
                   fC_perp_median=float(med_perp), fC_perp_trunc70=float(tr70))
        for mm in MARGINS:
            rec[f'Qwin_m{mm}_over_m{M0}'] = float((d[f'x_q{mm}'] + d[f'y_q{mm}']).sum() / d.Qwin.sum())
        rec['fC_perp_mean_with_sat'] = float(df[df.fwin > 0.6].fC_perp.mean())
        for q, val in (('mean', mean_perp), ('median', med_perp), ('trunc70', tr70)):
            ne_aval = val * E_PER_FC / IMAGING
            rec[f'G_{q}'] = float(ne_aval / (cen[q] * 28.4))
            rec[f'G_{q}_minion'] = float(ne_aval / (lo[q] * 28.4))
            rec[f'G_{q}_10GeV'] = float(ne_aval / (hi[q] * 28.4))
        summary.append(rec)
        # conversions of the fit units
        qwin = d.Qwin
        conv.append(dict(arm=arm,
                         fC_per_qtotal_ratio_of_means=float(d.fC.mean() / d.q_total.mean()),
                         fC_per_qtotal_median_ratio=float((d.fC / d.q_total).median()),
                         fC_per_qtotal_ratio_of_medians=float(d.fC.median() / d.q_total.median()),
                         corr_fC_qtotal=float(np.corrcoef(d.fC, d.q_total)[0, 1]),
                         area_per_qtotal_median=float((qwin / d.q_total).median()),
                         fC_per_peaksum_median=float((d.fC / (d[f'x_peaksum'] + d[f'y_peaksum'])).median()),
                         area_per_peaksum_median=float((qwin / (d.x_peaksum + d.y_peaksum)).median()),
                         qtotal_median=float(d.q_total.median()), fC_median=float(d.fC.median())))
        df.drop(columns=[]).to_parquet(os.path.join(io.data_root(), f'charges_{arm}.parquet'))
        # figure: fC_perp distribution vs Heed (central momentum mix) scaled by G_median
        hb = np.arange(0, np.percentile(d.fC_perp, 98) * 1.2, max(5, np.percentile(d.fC_perp, 98) / 60))
        ax.hist(d.fC_perp, bins=hb, histtype='step', density=True, label=f'{arm} data (n={n_ok})')
        hs = []
        for p in (1.0, 2.0, 4.0, 10.0):
            x = np.loadtxt(os.path.join(HEED_DIR, f'heed_p{p:g}_th0.txt'))[:, 1]
            hs.append(x)
        hs = np.concatenate(hs) * rec['G_median'] * IMAGING / E_PER_FC
        ax.hist(hs, bins=hb, histtype='step', density=True, label='Heed x G_median')
        ax.set_xlabel('charge on readout, x+y, normal incidence (fC)')
        ax.set_title(f'{arm} {HV[arm]} V')
        ax.legend(fontsize=7)
    figq.tight_layout()
    figq.savefig(os.path.join(out, 'charge_vs_heed.png'), dpi=130)
    plt.close(figq)
    S = pd.DataFrame(summary)
    C = pd.DataFrame(conv)
    S.to_csv(os.path.join(res, 'gain_summary.csv'), index=False)
    C.to_csv(os.path.join(res, 'qtotal_conversion.csv'), index=False)
    json.dump(dict(heed_per_mm_central=cen, heed_per_mm_min=lo, heed_per_mm_10GeV=hi,
                   adc_per_fc=ADC_PER_FC, area_ns=AREA_NS, imaging=IMAGING, margin_mm=M0),
              open(os.path.join(res, 'gain_inputs.json'), 'w'), indent=1)
    pd.set_option('display.width', 250)
    print(S.T.to_string())
    print(C.T.to_string())


if __name__ == '__main__':
    main()
