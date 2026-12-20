"""Axisymmetric electrostatics of one pillar cap on the drift side of the mesh (finite differences, Gauss-Seidel / sparse).
Domain: r < 2.64 mm (circle of the cell's area), 0 < z < 3 mm above the mesh plane.  Mesh plane z = 0 at V = 0 (a fine
mesh; the ~60 um leakage zone is neglected).  Cap: dielectric cylinder radius Rc, height 75 um (the third Dynamask layer),
eps 3.5.  Far field E0.  Electrons follow the field lines (low diffusion limit).  Output: the capture radius = radius at
z = 3 mm inside which field lines end on the cap, without charge and with the charge that stops further collection."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, json, sys
def solve(Rc, hc=.075, eps=3.5, E0=33., sig=None, Rmax=2.64, Z=3., dr=.02, dz=.0125):
    """V in volts, mm; E0 in V/mm; sig: surface charge on the cap top (V/mm units sigma/eps0) as function of r index"""
    nr, nz = int(round(Rmax / dr)), int(round(Z / dz)); r = (np.arange(nr) + .5) * dr; z = np.arange(nz + 1) * dz
    e = np.ones((nr, nz)); e[(r < Rc), :int(round(hc / dz))] = eps                 # cell-edge eps between z_j and z_j+1
    idx = lambda i, j: i * (nz + 1) + j; N = nr * (nz + 1); A = sp.lil_matrix((N, N)); b = np.zeros(N)
    I, J, V = [], [], []
    jc = int(round(hc / dz))
    for i in range(nr):
        for j in range(nz + 1):
            k = idx(i, j)
            if j == 0: I.append(k); J.append(k); V.append(1.); continue
            d = 0.; hz = dz if j < nz else dz / 2
            if j < nz: c = e[i, j] * r[i] * dr / dz; I.append(k); J.append(idx(i, j + 1)); V.append(-c); d += c
            else: b[k] += -E0 * r[i] * dr                                          # flux in from the top: V falls upward
            c = e[i, j - 1] * r[i] * dr / dz; I.append(k); J.append(idx(i, j - 1)); V.append(-c); d += c
            em = lambda a: .5 * (e[a, j - 1] + e[a, min(j, nz - 1)]) if j < nz else e[a, j - 1]
            if i > 0: c = 2 / (1 / em(i) + 1 / em(i - 1)) * i * dr * hz / dr; I.append(k); J.append(idx(i - 1, j)); V.append(-c); d += c
            if i < nr - 1: c = 2 / (1 / em(i) + 1 / em(i + 1)) * (i + 1) * dr * hz / dr; I.append(k); J.append(idx(i + 1, j)); V.append(-c); d += c
            if sig is not None and j == jc and r[i] < Rc: b[k] += sig[i] * r[i] * dr
            I.append(k); J.append(k); V.append(d)
    V = sl.spsolve(sp.csr_matrix((V, (I, J)), (N, N)), b).reshape(nr, nz + 1)
    return r, z, V, jc
def capture(Rc, r, z, V, jc, dr, dz, Rmax=2.64, E0=33.):
    """flux of field lines that end on the cap top or side, as an equivalent far-field radius"""
    m = r < Rc; Ez = -(V[:, jc + 1] - V[:, jc]) / dz; top = (Ez[m] * r[m] * dr).sum()          # V falls with z: E up = +
    i = np.where(~m)[0][0]; Er = -(V[i, 1:jc + 1] - V[i - 1, 1:jc + 1]) / dr
    side = (-Er * (i * dr) * dz).sum()
    f = top - 0 * side; f2 = f + max(-side, 0) if False else f
    return np.sqrt(max(2 * f / E0, 0)), np.sqrt(max(2 * (f + (Er * i * dr * dz).sum() * 1.), 0) / E0) if E0 else 0
if __name__ == '__main__':
    dr, dz = .02, .0125; out = {}
    for Rc in (.3, .45, .6, .9):
        r, z, V, jc = solve(Rc); cap = capture(Rc, r, z, V, jc, dr, dz)
        # charged: iterate surface charge until E_z just above the cap vanishes (no more electrons arrive)
        sig = np.zeros(len(r)); m = r < Rc
        for it in range(12):
            _, _, W, _ = solve(Rc, sig=sig); Ez = -(W[:, jc + 1] - W[:, jc]) / dz
            g = np.where(m, Ez, 0.); sig -= 3.0 * g
            if np.abs(g[m]).max() < .5: break
        q = -sig * 8.854e-12 * 1e3 / 1.602e-19 * 1e-6                                        # electrons / mm2
        out[Rc] = dict(uncharged=cap, Vcap=float(W[0, jc]), e_per_mm2=float((q[m] * r[m]).sum() / r[m].sum()), it=it, left=float(np.abs(g[m]).max()))
        print(Rc, {k: (np.round(v, 3) if not isinstance(v, int) else v) for k, v in out[Rc].items()}, flush=True)
    json.dump({str(k): v for k, v in out.items()}, open('/media/ucla/work/pillars/field.json', 'w'), default=float)
