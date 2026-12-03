"""a3_fixed_tau.py -- fit R(t) = c - dD exp(-t/tau) with tau fixed at the board-model value (17 ms) and at other values.

R(t) is the dedicated/parasitic gain ratio from results/q_vs_t_<arm>.csv (a1_main.py).  If the deficit is proportional to the
pulse intensity, dD = D_ded - D_par = D_par (dedicated carries twice the charge), predicted 4.5 % x ... see FINDINGS.md.
Fits use t >= TMIN (default 8 ms) and the bootstrap errors of R.  Writes results/fixed_tau_fit.csv.
    ../../.venv/bin/python a3_fixed_tau.py
"""
import numpy as np, pandas as pd
import common as C
rows = []
for arm in ['A', 'C', 'D']:
    t = pd.read_csv(f'{C.RES}/q_vs_t_{arm}.csv'); t = t[t.pt == 'ded']
    tmin = 25.0 if arm == 'D' else 8.0
    t = t[(t.t_mid >= tmin) & np.isfinite(t.R_ded_over_par) & (t.R_err > 0)]
    x, y, e = t.t_mid.to_numpy(), t.R_ded_over_par.to_numpy(), np.maximum(t.R_err.to_numpy(), 0.003)
    for tau in (10.0, 17.0, 30.0, 60.0, 1e9):
        for free_c in (False, True):
            f = np.exp(-x / tau)
            A = np.c_[np.ones_like(x) if free_c else np.zeros_like(x), -f] if free_c else (-f)[:, None]
            yy = y if free_c else y - 1.0
            w = 1 / e
            sol, *_ = np.linalg.lstsq(A * w[:, None], yy * w, rcond=None)
            cov = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
            chi2 = float(np.sum(((A @ sol - yy) * w) ** 2))
            rows.append(dict(arm=arm, tmin=tmin, tau_ms=tau, c_free=free_c, c=sol[0] if free_c else 1.0, dD=sol[-1], dD_err=float(np.sqrt(cov[-1, -1])),
                             chi2=chi2, ndof=len(x) - len(sol)))
r = pd.DataFrame(rows); r.to_csv(f'{C.RES}/fixed_tau_fit.csv', index=False)
print(r.round(4).to_string())
