"""flash_tau_free.py -- the sheet resistance from the recovery of the gain after the gamma flash (drain of the strips), per arm.
R(t) = c - dD exp(-t/tau), table and cuts of gain_recovery/a3_fixed_tau.py; tau scanned, c = 1 (the physical case: the gain recovers fully) and
c free. tau = L^2 rho_s c' / pi^2 with L = 411.5 mm, c' = 0.644 uF/m2 (0.594 to 0.761). Delta chi2 = 1 intervals, scaled by sqrt(chi2/ndf) if > 1."""
import json, math
from pathlib import Path
import numpy as np, pandas as pd
RES = Path(__file__).resolve().parents[3] / 'ntof_gamma_flash/gain_recovery/results'; K = math.pi ** 2 / .4115 ** 2 / .6437e-6 * 1e-3 / 1e6     # MOhm/sq per ms
T = np.geomspace(4, 600, 4000); out = {}
for arm in 'AC':
    g = pd.read_csv(RES / f'q_vs_t_{arm}.csv'); g = g[(g.pt == 'ded') & (g.t_mid >= 8) & np.isfinite(g.R_ded_over_par) & (g.R_err > 0)]
    t, y, e = g.t_mid.to_numpy(), g.R_ded_over_par.to_numpy(), np.maximum(g.R_err.to_numpy(), .003)
    for free in (False, True):
        c2 = []
        for tau in T:
            A = np.c_[-np.exp(-t / tau), np.ones_like(t)] / e[:, None]; b = y / e
            if not free: A, b = A[:, :1], (y - 1) / e
            s = np.linalg.lstsq(A, b, rcond=None)[0]; c2.append(np.sum((A @ s - b) ** 2))
        c2 = np.array(c2); i = c2.argmin(); nd = len(t) - 2 - free; k = max(1, c2[i] / nd); ok = T[c2 < c2[i] + k]
        o = dict(tau=T[i], lo=ok[0], hi=ok[-1], chi2=c2[i], ndf=nd, rho=T[i] * K, rho_lo=ok[0] * K, rho_hi=ok[-1] * K); out[f"{arm} {'offset free' if free else 'full recovery'}"] = o
        print(f"{arm} {'offset free  ' if free else 'full recovery'}: tau {T[i]:.0f} ms ({ok[0]:.0f} to {ok[-1]:.0f}), chi2 {c2[i]:.1f}/{nd} -> rho_s {T[i]*K:.1f} MOhm/sq ({ok[0]*K:.1f} to {ok[-1]*K:.1f})")
json.dump(out, open('flash_tau_free.json', 'w'), indent=1, default=float)
