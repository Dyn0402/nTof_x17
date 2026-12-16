#!/usr/bin/env python3
"""Refit the dedicated/parasitic gain ratio R(t) of ntof_gamma_flash/gain_recovery at the drain times of the measured spreading.

Same table, cut (t >= 8 ms, 25 ms for D) and model as gain_recovery/a3_fixed_tau.py: R = c - dD exp(-t / tau), c = 1 or free.
tau comes from diffusivity_and_drain.py (A 41 ms, C 34 ms, D 23 ms) instead of the 17 ms of the frozen 2 MOhm/sq.
Writes nothing. Usage: .venv/bin/python docs/detector_spec/rework_2026-12-16/flash_recovery_tau.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2
RES = Path(__file__).resolve().parents[3] / 'ntof_gamma_flash/gain_recovery/results'
for arm, meas in (('A', 41.), ('C', 34.), ('D', 23.)):
    g = pd.read_csv(RES / f'q_vs_t_{arm}.csv')
    g = g[(g.pt == 'ded') & (g.t_mid >= (25. if arm == 'D' else 8.)) & np.isfinite(g.R_ded_over_par) & (g.R_err > 0)]
    t, y, e = g.t_mid.to_numpy(), g.R_ded_over_par.to_numpy(), np.maximum(g.R_err.to_numpy(), 0.003)
    for tau in (17., meas):
        for free in (False, True):
            f = np.exp(-t / tau)
            A = np.c_[np.ones_like(t), -f] if free else -f[:, None]
            b = y if free else y - 1
            W = 1 / e ** 2
            cov = np.linalg.inv(A.T @ (W[:, None] * A)); s = cov @ (A.T @ (W * b))
            x2 = float(np.sum(W * (b - A @ s) ** 2)); n = len(t) - A.shape[1]
            print(f"{arm} tau {tau:.0f} ms, {'offset free' if free else 'no offset  '}: deficit at t = 0 {100 * s[-1]:.1f} +- {100 * cov[-1, -1] ** .5:.1f} %"
                  + (f', c {s[0]:.3f}' if free else '          ') + f', chi2 {x2:.1f}/{n}, p {chi2.sf(x2, n):.2g}')
