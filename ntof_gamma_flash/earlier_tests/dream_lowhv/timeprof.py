"""timeprof.py -- question (2): the time structure of the flash on DREAM (20 ns), aligned on the PS trigger.

For each configuration and view, the flash waveform is the dedicated-pulse mean over live connectors at
V_hi minus the same at V_lo (flashprofile.choose: highest non-railing voltage and ~40 V below). The pickup,
which is the same at both voltages, cancels. The waveform is normalised to its area over 0.4-4 us.

The single-deposit response of DREAM is measured in the same sub-runs from late (> 4 us), isolated,
unsaturated hits (reduce.py snippets): it contains the shaper, the ion signal and the spread of one
deposit. It is compared with the shaper model of MX17_Geant (180 ns, 50 us CSA, no PZC residual).

The current (rate of charge arrival at the mesh) is unfolded on a 20 ns grid with the measured
single-deposit response (non-negative least squares, second-difference regularisation, the largest
regularisation within chi2/ndf + 1 of the minimum). The response's time origin is put at the model's
impulse time (its 50 % rise is 77 ns after the impulse in the model). From the current we quote t10,
t50, t90 of the charge between 0.4 and T_END (T_END = 1.4 us for 6 and 11 mm, 3.5 us for 30 mm) and a
forward fit of an exponentially modified Gaussian (onset mu, spread sigma, decay tau) plus a Gaussian
for the later neutron-recoil bump.

    ../../../.venv/bin/python timeprof.py
Outputs: results/timeprof.csv, results/timeprof_waves.npz, results/single_deposit_response.csv,
         out/timeprof_gaps.png, out/timeprof_kernel.png, out/timeprof_drift_fields.png

Quality flag view_disagreement: rms over 0.4-1.5 us of (FEU 5 - FEU 4) normalised waveforms, relative
to the peak. Both views collect the same avalanche charge, so a large value (run_139: a +/- feature at
0.65-0.85 us of opposite sign in the two views) marks pickup that does not cancel in the difference.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import lh_io as io  # noqa: E402
import flashprofile as pf  # noqa: E402
import tp_lib as tl  # noqa: E402
from configs import CONF, sub as subname  # noqa: E402

NS = 510
T = np.arange(NS) * 20.0
J0, J1 = 15, 300


def kernel_for(run, drift, Vs, feu):
    subs = [subname(V, drift) for V in Vs]
    r = tl.single_kernel('feb', run, subs, feu, s_min=200)
    return r


def analyse(label, run, drift, Vh, Vl, feu, t_end, kern, j0=J0):
    C, Ce, cons, r_hi = tl.diff_wave('feb', run, subname(Vh, drift), subname(Vl, drift), feu)
    a = C[20:200].sum()
    C, Ce = C / a, Ce / a
    tg, k, ke, nk = kern
    th, h = tl.shaper_kernel()
    t50m = th[np.argmax(h > 0.5)]
    ns = len(C)                                  # 500 samples before 18 Feb, 510 after
    Tn = np.arange(ns) * 20.0
    R = tl.response_matrix(ns, j0, J1, tg + t50m, k)
    err = np.sqrt(Ce ** 2 + (0.003 * C.max()) ** 2)
    m = Tn < 8000
    (lam, I, chi), _ = tl.unfold_auto(C[m], err[m], R[m])
    tgr = np.arange(j0, J1) * 20.0
    st = tl.current_stats(tgr, I, j0 * 20.0 + 100.0, t_end)
    p, e, chif, cur = tl.forward_fit(C, err, R, tgr, m, [1, 650, 40, 150, 0.1, 2000, 400])
    # onset: first grid time where the unfolded current reaches 10 % of its maximum
    t_on = float(tgr[np.argmax(I > 0.1 * I.max())])
    # the waveform's own shape numbers
    pk = int(np.argmax(C[20:200]) + 20)
    half = np.flatnonzero(C > 0.5 * C[pk])
    on = np.flatnonzero(C[:pk] < 0.1 * C[pk])
    row = dict(label=label, run=run, drift_V=drift, Vh=Vh, Vl=Vl, feu=feu, n_cons=len(cons), lam=lam,
               unfold_chi2ndf=chi, cur_onset=t_on, wave_t_peak=Tn[pk], wave_fwhm=Tn[half[-1]] - Tn[half[0]] if len(half) else np.nan,
               wave_t10=Tn[on[-1]] if len(on) else np.nan, **{f'cur_{k_}': v for k_, v in st.items()},
               emg_mu=p[1], emg_mu_err=e[1], emg_sig=p[2], emg_sig_err=e[2], emg_tau=p[3], emg_tau_err=e[3],
               bump_frac=float(np.sum(p[4] * np.exp(-0.5 * ((tgr - p[5]) / p[6]) ** 2)) * 20 / max(cur.sum(), 1e-9)),
               bump_mu=p[5], bump_sig=p[6], emg_chi2ndf=chif,
               frac_after_t_end=float(I[tgr >= t_end].sum() / I.sum()), kernel_n=nk)
    return row, C, I, tgr, cur


def main():
    rows, waves = [], {}
    kerns = {}
    jobs = []
    for key, cfg in CONF.items():
        try:
            ch = pf.choose(cfg)
        except Exception as e:  # noqa: BLE001
            print('skip', key, e)
            continue
        if ch is None:
            continue
        Vh, Vl, _ = ch
        jobs.append((key, cfg['run'], cfg['drift_V'], Vh, Vl, 3500.0 if cfg['gap_mm'] >= 30 else 1400.0, cfg))
    # runs 26-33 (500 samples, early February) see the flash ~0.35 us earlier in the window: start the
    # unfolding grid at 0.1 us for them instead of 0.3 us
    # drift-field series in run_139 (6 mm) and run_141 (11 mm)
    jobs += [('cf6_carbon_20_drift500', 'run_139', 500, 490, 450, 1400.0, CONF['cf6_carbon_20']),
             ('cf6_carbon_20_drift250', 'run_139', 250, 490, 450, 1400.0, CONF['cf6_carbon_20'])]
    for key, run, drift, Vh, Vl, t_end, cfg in jobs:
        Vs = pf.volts(run, drift)
        for feu in (4, 5):
            kk = (run, feu)
            if kk not in kerns:
                kd = pf.volts(run, cfg['drift_V'])
                kerns[kk] = kernel_for(run, cfg['drift_V'], kd, feu)
            if kerns[kk] is None:
                continue
            if Vh not in Vs or Vl not in Vs:
                continue
            try:
                row, C, I, tgr, cur = analyse(key, run, drift, Vh, Vl, feu, t_end, kerns[kk],
                                              j0=5 if cfg['gap_mm'] >= 30 else J0)
            except Exception as e:  # noqa: BLE001
                print('fail', key, feu, e)
                continue
            row.update(gap_mm=cfg['gap_mm'], target=cfg['target'], dist_cm=cfg['dist_cm'], frame=cfg['frame'])
            rows.append(row)
            waves[f'{key}|{feu}|C'] = C
            waves[f'{key}|{feu}|I'] = I
            waves[f'{key}|{feu}|fit'] = cur
            waves[f'{key}|{feu}|tgr'] = tgr
            print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()})
    df = pd.DataFrame(rows)
    # quality flag: the two views see the same charge, so their normalised waveforms should agree; a
    # difference means pickup that does not cancel in the V_hi - V_lo difference.
    agree = {}
    for key in df.label.unique():
        if f'{key}|4|C' in waves and f'{key}|5|C' in waves:
            a, b = waves[f'{key}|4|C'], waves[f'{key}|5|C']
            n = min(len(a), len(b))
            d = (b[:n] - a[:n])[20:75]
            agree[key] = float(np.sqrt(np.mean(d ** 2)) / a[20:75].max())
    df['view_disagreement'] = df.label.map(agree)
    df.to_csv(os.path.join(io.results_dir(), 'timeprof.csv'), index=False, float_format='%.4g')
    np.savez_compressed(os.path.join(io.results_dir(), 'timeprof_waves.npz'), tgr=np.arange(J0, J1) * 20.0,
                        **waves)
    # kernels
    th, h = tl.shaper_kernel()
    t50m = th[np.argmax(h > 0.5)]
    fig, ax = plt.subplots(figsize=(8, 5))
    krows = []
    for (run, feu), kv in kerns.items():
        if kv is None:
            continue
        tg, k, ke, n = kv
        lab = [c for c, v in CONF.items() if v['run'] == run][0]
        ax.plot(tg + t50m, k, lw=1, label=f'{lab} FEU{feu} (n={n})')
        half = np.flatnonzero(k > 0.5)
        krows.append(dict(config=lab, run=run, feu=feu, n=n, fwhm_ns=(half[-1] - half[0]) * 20.0,
                          undershoot_min=float(k.min()), t_peak_after_50rise=float(tg[np.argmax(k)])))
    ax.plot(th, h, 'k--', lw=2, label='DREAM shaper model (180 ns, beta=0)')
    hm = np.flatnonzero(h > 0.5)
    krows.append(dict(config='shaper model', run='', feu=0, n=0, fwhm_ns=float(th[hm[-1]] - th[hm[0]]),
                      undershoot_min=float(h.min()), t_peak_after_50rise=float(th[np.argmax(h)] - t50m)))
    ax.set_xlim(-100, 1200)
    ax.set_xlabel('t [ns] after the impulse (data aligned on the model 50 % rise)')
    ax.set_ylabel('peak-normalised response')
    ax.grid(alpha=.3)
    ax.legend(fontsize=6)
    ax.set_title('Single-deposit response: late isolated hits vs shaper model')
    plt.tight_layout()
    plt.savefig(os.path.join(io.out_root(), 'timeprof_kernel.png'), dpi=90)
    plt.close()
    pd.DataFrame(krows).to_csv(os.path.join(io.results_dir(), 'single_deposit_response.csv'), index=False,
                               float_format='%.4g')
    # gap comparison figure (FEU 4)
    sel = {'6 mm carbon frame (run_139)': 'cf6_carbon_20', '11 mm (run_141)': 'cf11_carbon_20',
           '30 mm Al frame (run_33)': 'al30_carbon_20', '6 mm Al frame (run_84)': 'al6_carbon_20'}
    for fname, series in [('timeprof_gaps.png', sel),
                          ('timeprof_drift_fields.png', {'6 mm, drift 1000 V (1667 V/cm)': 'cf6_carbon_20',
                                                         '6 mm, drift 500 V (833 V/cm)': 'cf6_carbon_20_drift500',
                                                         '6 mm, drift 250 V (417 V/cm)': 'cf6_carbon_20_drift250'})]:
        fig, axs = plt.subplots(2, 2, figsize=(15, 9))
        for j, feu in enumerate((4, 5)):
            for lab, key in series.items():
                if f'{key}|{feu}|C' not in waves:
                    continue
                C = waves[f'{key}|{feu}|C']
                I = waves[f'{key}|{feu}|I']
                axs[0, j].plot(np.arange(len(C)) * 0.02, C / C.max(), lw=1.2, label=lab)
                axs[1, j].step(waves[f'{key}|{feu}|tgr'] / 1000, I / I.max(), where='post', lw=1, label=lab)
            axs[0, j].set_title(f'FEU {feu}: flash waveform (V_hi - V_lo), carbon target, dedicated pulses')
            axs[1, j].set_title(f'FEU {feu}: unfolded current (measured single-deposit response)')
            for a in axs[:, j]:
                a.set_xlim(0, 4)
                a.grid(alpha=.3)
                a.legend(fontsize=7)
                a.set_xlabel('t [us] after the start of the DREAM window (fixed delay after the PS trigger)')
        plt.tight_layout()
        plt.savefig(os.path.join(io.out_root(), fname), dpi=85)
        plt.close()
    pd.set_option('display.width', 250)
    print(df[['label', 'feu', 'Vh', 'Vl', 'wave_t_peak', 'wave_fwhm', 'cur_t10', 'cur_t50', 'cur_t90', 'cur_w1090',
              'emg_mu', 'emg_sig', 'emg_tau', 'bump_frac', 'bump_mu', 'frac_after_t_end', 'view_disagreement']]
          .round(3).to_string())


if __name__ == '__main__':
    main()
