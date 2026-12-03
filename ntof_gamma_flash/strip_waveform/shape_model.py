"""Forward model of the bunch-averaged strip pulse (library for t02_shape_fit.py).

Time axis: ns relative to each bunch's PKUP peak, 1-ns grid on [T_LO, T_HI).

  D(t)     deposition-time profile of primary ionisation: piecewise constant on
           bins whose edges are given relative to T_REF (the scintillator flash
           onset relative to PKUP); weights sum to one.
  f_T(tau) drift-time distribution for depth profile rho(z) over the gap: a box
           0..T(V_drift); rho piecewise constant in NZ depth bins (fractions of
           the gap); the far end smeared by a Gaussian of width sig_end * T
           (gap / velocity spread along the 40-cm comb, fringe field).
  R        = D (x) f_T, unit area: arrival rate of primary electrons at the mesh.
  F        = cumulative R.
  I(t)     = A R / (1 + k A F): avalanche current with the gain sagging as the
           charge already landed lowers the amplification voltage,
           dS/dt = A R exp(-k S)  =>  S = ln(1 + k A F) / k.
           k = (dV/dQ_strip) / V_e.  The c'-prediction is 1/(0.425 A_band c' V_e).
  s        = I (x) h  (h: measured single-deposit response, unit area)
           then a first-order AC coupling with time constant tau_ac.

All charges in pC, currents in pC/ns. A is the sag-free strip charge (the charge the
strip would have received over the whole window at the plateau's initial gain).
"""
import numpy as np
from scipy.signal import fftconvolve, lfilter
from scipy.special import erfc

from common import FC_PER_COUNT_NS_AUG

T_LO, T_HI = -2000, 16600
NT = T_HI - T_LO
TGRID = np.arange(T_LO, T_HI)
PC_PER_COUNT_NS = FC_PER_COUNT_NS_AUG * 1e-3


def bin_edges_data():
    """Data binning on the PKUP-relative axis: fine on the pulse, coarse on the tail."""
    e = list(range(-1850, 500, 5)) + list(range(500, 3000, 50)) + list(range(3000, 16501, 500))
    return np.array(e)


class Model:
    def __init__(self, h_t, h, t_ref, d_edges, nz=1, drift_levels=(700, 600, 500)):
        self.h = h / h.sum()
        self.h_off = int(-h_t[0])            # h starts at h_t[0] (negative)
        self.t_ref = t_ref
        self.d_edges = np.asarray(d_edges, float)
        self.nd = len(d_edges) - 1
        self.nz = nz
        self.drifts = list(drift_levels)
        # indicator of each D bin on the grid
        a = self.t_ref + self.d_edges
        self.d_idx = []
        for j in range(self.nd):
            lo = int(np.clip(np.ceil(a[j]) - T_LO, 0, NT))
            hi = int(np.clip(np.ceil(a[j + 1]) - T_LO, 0, NT))
            self.d_idx.append((lo, hi))

    def D(self, w):
        d = np.zeros(NT)
        for (lo, hi), wj in zip(self.d_idx, w):
            if hi > lo:
                d[lo:hi] = wj / (hi - lo)
        return d

    def fT(self, T, rho, sig_rel):
        tau = np.arange(0, int(T * 1.6) + 50, dtype=float)
        z = tau / T
        edges = np.linspace(0, 1, self.nz + 1)
        k = np.clip(np.searchsorted(edges, z, side='right') - 1, 0, self.nz - 1)
        r = np.asarray(rho)[k]
        # beyond the gap: continue the last bin's density into the smeared end
        sig = max(sig_rel * T, 1.0)
        r = r * 0.5 * erfc((tau - T) / (np.sqrt(2) * sig))
        return r / r.sum()

    def R(self, w, T, rho, sig_rel):
        r = fftconvolve(self.D(w), self.fT(T, rho, sig_rel))[:NT]
        return np.clip(r, 0, None)

    def signal(self, R, A, k, tau_ac, kappa=None):
        """kappa (if given) replaces k*A as the sag coefficient (dimensionless, per unit F)."""
        F = np.cumsum(R)
        kap = k * A if kappa is None else kappa
        I = A * R / (1.0 + kap * F)
        s = fftconvolve(I, self.h)[self.h_off:self.h_off + NT]
        if tau_ac and np.isfinite(tau_ac):
            a = np.exp(-1.0 / tau_ac)
            y = lfilter([1.0 / tau_ac], [1.0, -a], s)
            s = s - y
        return s / PC_PER_COUNT_NS          # counts


def rebin(x_grid, edges):
    """Average a 1-ns grid quantity (on TGRID) into data bins."""
    i = edges - T_LO
    return np.add.reduceat(x_grid, i)[:-1] / np.diff(edges)
