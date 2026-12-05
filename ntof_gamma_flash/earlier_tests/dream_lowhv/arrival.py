"""arrival.py -- separate the particle arrival-time spread from the electron drift time in the flash current.

Model: the ionisation is made uniformly in depth across the drift gap g at the moment a particle
crosses it, so a burst of particles at time t gives a current that is a box of length T_d = g / v_d
(electron drift time across the gap; Magboltz v_d at the run's drift field, vdrift.py). The measured
flash waveform (V_hi - V_lo, timeprof.py) is then
    C(t) = [ A (x) Box(T_d) (x) K ](t),
where K is the measured single-deposit response (late isolated hits) and A(t) is the arrival-time
distribution of the ionising particles, modelled as an exponentially modified Gaussian (onset mu,
spread sigma, tail tau) plus a Gaussian for the later neutron-recoil bump. Longitudinal diffusion
(< 30 ns rms over 6 mm) is neglected.

A second fit leaves the drift time free (Td_free), to compare with Magboltz.

If the model is right, the arrival parameters do not depend on the drift field: run_139 has the same
6 mm gap at drift 1000, 500 and 250 V, where T_d changes by a factor ~2-3. That is the test.

    ../../../.venv/bin/python arrival.py
Outputs: results/arrival.csv, out/arrival_fits.png
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

import lh_io as io  # noqa: E402
import timeprof as tpf  # noqa: E402
import tp_lib as tl  # noqa: E402
import flashprofile as pf  # noqa: E402
from configs import CONF, sub as subname  # noqa: E402

DT = 20.0
L_M = 19.5
MN = 939.565

JOBS = [  # label, config key, drift V, V_hi, V_lo, FEU list
    ('6 mm, Al frame, carbon (run_84), 1667 V/cm', 'al6_carbon_20', 1000, 460, 420),
    ('6 mm, Al frame, B4C (run_88), 1667 V/cm', 'al6_b4c_20', 1000, 470, 430),
    ('6 mm, Al frame, lead (run_86), 1667 V/cm', 'al6_lead_20', 1000, 470, 430),
    ('6 mm, carbon frame, B4C 20 cm (run_131), 1667 V/cm', 'cf6_b4c_20', 1000, 470, 430),
    ('6 mm, carbon frame, lead 55 cm (run_126), 1667 V/cm', 'cf6_lead_55', 1000, 495, 455),
    ('6 mm, carbon target (run_139), 1667 V/cm', 'cf6_carbon_20', 1000, 460, 420),
    ('6 mm, carbon target (run_139), 833 V/cm', 'cf6_carbon_20', 500, 490, 450),
    ('6 mm, carbon target (run_139), 417 V/cm', 'cf6_carbon_20', 250, 490, 450),
    ('30 mm, Al frame, carbon (run_33), 200 V/cm', 'al30_carbon_20', 600, 400, 360),
    ('30 mm, Al frame, none (run_26), 200 V/cm', 'al30_none_20', 600, 400, 360),
]


def vdrift(E):
    d = pd.read_csv(os.path.join(io.results_dir(), 'vdrift_he_eth.csv'))
    return float(np.interp(np.log(E), np.log(d.E_Vcm), d.v_cm_per_us))


def model_current(tf, p, Td):
    """arrival A on a fine 5 ns grid, convolved with a box of length Td; returns the current per
    20 ns grid bin (sum over the bin)."""
    a, mu, sig, tau, b, mu2, s2 = p
    A = tl.emg(tf, a, mu, sig, tau) + b * np.exp(-0.5 * ((tf - mu2) / s2) ** 2)
    A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)    # EMG overflows for tau -> 0
    nb = max(int(round(Td / 5.0)), 1)
    box = np.ones(nb) / nb
    I = np.convolve(A, box)[:len(tf)] * 5.0
    return I.reshape(-1, 4).sum(1)


def fit(C, err, R, j0, j1, Td, mask, free_td=False):
    """free_td: the drift time is a fit parameter (8th), started at Td."""
    tf = np.arange(j0 * 4, j1 * 4) * 5.0 + 2.5

    def res(p):
        return ((R @ model_current(tf, p[:7], p[7] if free_td else Td) - C) / err)[mask]
    lo = [0, 0, 5, 5, 0, 1000, 100] + ([50] if free_td else [])
    hi = [np.inf, 1500, 800, 3000, np.inf, 3500, 1500] + ([6000] if free_td else [])
    best = None
    for mu0 in ((100, 300, 500, 650) if not free_td else (300, 500)):
        for tau0 in ((50, 150, 400) if not free_td else (80, 300)):
            for f in ((0.6, 1.0, 1.5) if free_td else (1.0,)):
                p0 = [C.sum() * 1.0, mu0, 60, tau0, 0.001, 2000, 400] + ([Td * f] if free_td else [])
                s = least_squares(res, p0, bounds=(lo, hi), max_nfev=20000)
                if best is None or s.cost < best.cost:
                    best = s
    n = len(best.x)
    ndf = max(mask.sum() - n, 1)
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * max(1.0, 2 * best.cost / ndf)
        e = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        e = np.full(n, np.nan)
    return best.x, e, 2 * best.cost / ndf, tf


def arrival_stats(tf, p):
    a, mu, sig, tau = p[:4]
    A = np.nan_to_num(tl.emg(tf, a, mu, sig, tau), nan=0.0, posinf=0.0, neginf=0.0)
    c = np.cumsum(A)
    c = c / c[-1]
    q = lambda f: float(np.interp(f, c, tf))  # noqa: E731
    return q(0.1), q(0.5), q(0.9)


def e_mev(dt_ns):
    """kinetic energy of a neutron arriving dt_ns after the photons (L = 19.5 m)."""
    tof = dt_ns * 1e-9 + L_M / 2.998e8
    beta = L_M / tof / 2.998e8
    return MN * (1 / np.sqrt(1 - beta ** 2) - 1)


def main():
    th, h = tl.shaper_kernel()
    t50m = th[np.argmax(h > 0.5)]
    rows = []
    fig, axs = plt.subplots(len(JOBS), 2, figsize=(14, 2.6 * len(JOBS)))
    for i, (lab, key, drift, Vh, Vl) in enumerate(JOBS):
        cfg = CONF[key]
        gap = cfg['gap_mm'] / 10.0
        E = drift / gap
        v = vdrift(E)
        Td = gap / v * 1000.0
        j0 = 5 if cfg['gap_mm'] >= 30 else tpf.J0
        j1 = tpf.J1
        for j, feu in enumerate((4, 5)):
            kd = pf.volts(cfg['run'], cfg['drift_V'])
            kern = tl.single_kernel('feb', cfg['run'], [subname(V, cfg['drift_V']) for V in kd], feu, s_min=200)
            C, Ce, cons, _ = tl.diff_wave('feb', cfg['run'], subname(Vh, drift), subname(Vl, drift), feu)
            a = C[20:200].sum()
            C, Ce = C / a, Ce / a
            ns = len(C)
            Tn = np.arange(ns) * DT
            tg, k, ke, nk = kern
            R = tl.response_matrix(ns, j0, j1, tg + t50m, k)
            err = np.sqrt(Ce ** 2 + (0.003 * C.max()) ** 2)
            m = Tn < 8000
            p, e, chi, tf = fit(C, err, R, j0, j1, Td, m)
            t10, t50, t90 = arrival_stats(tf, p)
            pf_, ef_, chif, _ = fit(C, err, R, j0, j1, Td, m, free_td=True)
            f10, f50, f90 = arrival_stats(tf, pf_)
            frac_bump = float(p[4] * p[6] * np.sqrt(2 * np.pi) / (p[0] + p[4] * p[6] * np.sqrt(2 * np.pi)))
            rows.append(dict(label=lab, key=key, run=cfg['run'], feu=feu, gap_mm=cfg['gap_mm'], E_drift_Vcm=E,
                             v_drift_cm_us=v, T_drift_ns=Td, mu=p[1], mu_err=e[1], sigma=p[2], sigma_err=e[2],
                             tau=p[3], tau_err=e[3], arr_t10=t10, arr_t50=t50, arr_t90=t90, arr_w1090=t90 - t10,
                             arr_t50_minus_t10=t50 - t10, E_at_t50_MeV=e_mev(t50 - t10),
                             E_at_t90_MeV=e_mev(t90 - t10), bump_mu=p[5], bump_sigma=p[6], bump_frac=frac_bump,
                             chi2ndf=chi, Td_free=pf_[7], Td_free_err=ef_[7], free_arr_t10=f10,
                             free_arr_w1090=f90 - f10, free_arr_t50_minus_t10=f50 - f10, free_chi2ndf=chif))
            print({k_: (round(v_, 1) if isinstance(v_, float) else v_) for k_, v_ in rows[-1].items()}, flush=True)
            ax = axs[i, j]
            ax.plot(Tn / 1000, C / C.max(), 'k-', lw=1.2, label='measured waveform')
            ax.plot(Tn / 1000, (R @ model_current(tf, p, Td)) / C.max(), 'r--', lw=1,
                    label=f'fit, chi2/ndf {chi:.1f}')
            Af = tl.emg(tf, *p[:4])
            ax.plot(tf / 1000, Af / Af.max(), 'b-', lw=1, label=f'arrival (EMG), 10-90 % {t90 - t10:.0f} ns')
            ax.axvspan(t10 / 1000, t10 / 1000 + Td / 1000, color='g', alpha=0.1, label=f'drift time {Td:.0f} ns')
            ax.set_xlim(0, 4 if cfg['gap_mm'] >= 30 else 2.5)
            ax.grid(alpha=.3)
            ax.legend(fontsize=6)
            ax.set_title(f'{lab}, FEU {feu}', fontsize=8)
    axs[-1, 0].set_xlabel('t in DREAM window [us]')
    axs[-1, 1].set_xlabel('t in DREAM window [us]')
    plt.tight_layout()
    plt.savefig(os.path.join(io.out_root(), 'arrival_fits.png'), dpi=75)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(io.results_dir(), 'arrival.csv'), index=False, float_format='%.4g')
    pd.set_option('display.width', 250)
    print(df[['label', 'feu', 'v_drift_cm_us', 'T_drift_ns', 'mu', 'sigma', 'tau', 'arr_t10', 'arr_t50', 'arr_t90',
              'arr_w1090', 'E_at_t50_MeV', 'E_at_t90_MeV', 'bump_frac', 'chi2ndf', 'Td_free', 'Td_free_err',
              'free_arr_t10', 'free_arr_w1090', 'free_chi2ndf']].round(2).to_string())


if __name__ == '__main__':
    main()
