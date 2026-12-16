"""strip_capacitance.py -- the capacitance of one resistive strip (486 um on 780) to its surroundings, against the sheet formula.

D = 1/(rho_s c'). The conversion of D into rho_s uses c' = eps0 (1/gap + eps/d) of an infinite sheet over a CONTINUOUS pad plane, times the solver's
D_eff/D_sheet = 0.902. The real strip has fringe fields (c' up) and sits over gaps in the copper of the pads (c' down). 2-D finite
differences, cross-section perpendicular to the strips: pads 680 on 780 um, 30 um thick, L5 copper 100 um below, insulator 53 um (eps 3.5, ALSO
between the pads), gas 150 um, mesh. All metal grounded, neighbouring strips at 0 V or floating. The gaps of the pads along the strip
(100 of 780 um) are treated with the same ratio, in the last column.
"""
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
H, P, E0 = 2.5, 780., 8.854e-12
LOW, T, INS, GAS, NP = 100., 30., 53., 150., 5


def cap(phase, plane=False, width=486., neigh='float', strips=True):
    nx = int(NP * P / H); x = (np.arange(nx) + .5) * H; top = LOW + T + INS; kt = int(round(top / H)); nz = kt + int(GAS / H)
    z = (np.arange(nz) + .5) * H; eps = np.where(z < LOW, 4.4, np.where(np.arange(nz) < kt, 3.5, 1.))[:, None] * np.ones(nx)
    c = -np.ones((nz, nx), int)
    u = (x % P) - P / 2
    c[(z > LOW) & (z < LOW + T)] = np.where((np.abs(u) < 340) | plane, 0, -1)
    us = (x - phase) % P - P / 2; n = np.floor((x - phase) / P).astype(int) % NP            # phase 0: strip centred on a pad
    on = np.abs(us) < width / 2
    c[kt - 1] = np.where(on, n + 1, c[kt - 1])
    idx = np.arange(nz * nx).reshape(nz, nx); ex = 2 * eps * np.roll(eps, -1, 1) / (eps + np.roll(eps, -1, 1)); ez = 2 * eps[1:] * eps[:-1] / (eps[1:] + eps[:-1])
    I = np.r_[idx.ravel(), idx[:-1].ravel()]; J = np.r_[np.roll(idx, -1, 1).ravel(), idx[1:].ravel()]; V = np.r_[ex.ravel(), ez.ravel()]
    A = coo_matrix((np.r_[V, V], (np.r_[I, J], np.r_[J, I])), shape=(nz * nx,) * 2).tocsr(); D = np.asarray(A.sum(1)).ravel()
    D[idx[0]] += 2 * eps[0]; D[idx[-1]] += 2 * eps[-1]; q = c.ravel(); fr = q < 0; L = splu((coo_matrix((D[fr], (np.arange(fr.sum()),) * 2)) - A[fr][:, fr]).tocsc())
    C = np.zeros((NP, NP))
    for a in range(NP):
        v = (q == a + 1).astype(float); v[fr] = L.solve(A[fr][:, ~fr] @ v[~fr]); Q = D * v - A @ v
        C[:, a] = [Q[q == b + 1].sum() for b in range(NP)]
    m = NP // 2
    if neigh == 'float':                                                                   # neighbours carry no net charge
        o = [k for k in range(NP) if k != m]; cc = C[m, m] - C[m, o] @ np.linalg.solve(C[np.ix_(o, o)], C[o, m])
    else: cc = C[m, m]
    return cc * E0 / (width * 1e-6)                                                         # F/m2 of strip


if __name__ == '__main__':
    sheet = E0 * (1 / 150e-6 + 3.5 / 53e-6); out = dict(sheet=sheet)
    print(f'sheet formula c\' = {sheet*1e6:.3f} uF/m2')
    for neigh in ('float', 'ground'):
        pl = cap(0, True, neigh=neigh); r = {}
        for lab, ph in (('strip centred on a pad', 0.), ('a quarter off', 195.), ('strip over the border', 390.)):
            v = cap(ph, neigh=neigh); r[lab] = v
            print(f"neighbours {neigh:6s} {lab:24s}: c' {v*1e6:.3f} uF/m2, / sheet {v/sheet:.2f}, / same strip over continuous copper {v/pl:.2f}")
        g = np.mean([cap(p, neigh=neigh) for p in (0, 195, 390, 585)]) / pl
        out[neigh] = dict(continuous=pl, **r, mean_ratio_gaps=g, full=pl * g * g)
        print(f"neighbours {neigh:6s} continuous copper {pl*1e6:.3f} ({pl/sheet:.2f} x sheet); gaps across the strips x{g:.2f}; with the gaps along the strips too: c' = {pl*g*g*1e6:.3f} = {pl*g*g/sheet:.2f} x sheet")
    json.dump(out, open('strip_capacitance.json', 'w'), indent=1)
