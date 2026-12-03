"""wmodel.py -- DREAM response of a drift column, for the window fraction of the 1200-ns record.

Not run directly. The summed waveform of a track (sum over its strips, ADC per sample) is modelled as
    S(t) = A * R(t - t0; T)
with R the shaper impulse response h (unit peak, 180 ns peaking, MX17_Geant response/dream/shaper.py with the
run_149 register 1 = 0x891F 0xD023) convolved with a uniform arrival-time density of width T (unit integral).
The area of R is AREA_NS = 306 ns, so the total charge area of the track in ADC*ns is A * AREA_NS whatever part
of it falls in the record. The record samples t_i = i * 60 ns, i = 0..19 (the phase is absorbed in t0).
Ion drift in the 128-150 um gap (~100 ns) and longitudinal diffusion (~20-30 ns) are optional extra smearing
(rect of width ION_NS).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser('~/PycharmProjects/MX17_Geant'))
from response.dream.shaper import DreamShaper  # noqa: E402

DT = 1.0
_sh = DreamShaper(reg1=0xD023, reg1_hi=0x891F, reg6=0xFFFF, pzc_residual=0.0, dt_ns=DT, t_max_ns=12000.0)
H_T = _sh.t
H = _sh.h / _sh.h.max()
AREA_NS = float(H.sum() * DT)
CUM = np.concatenate([[0.0], np.cumsum(H) * DT])      # CUM[j] = integral of H over [0, j*DT)
NS, DT_S = 20, 60.0
T_S = np.arange(NS) * DT_S


def _cum(t):
    j = np.clip(t / DT, 0, len(CUM) - 1)
    j0 = np.floor(j).astype(int)
    j1 = np.minimum(j0 + 1, len(CUM) - 1)
    f = j - j0
    return CUM[j0] * (1 - f) + CUM[j1] * f


def resp(t, t0, T, ion=0.0):
    """R(t - t0) for a uniform column of width T (ns), unit total charge -> peak-normalised h units."""
    t = np.asarray(t, float) - t0
    if ion <= 0:
        return (_cum(t) - _cum(t - T)) / T
    # extra rect smearing of width ion: average over 9 sub-shifts
    sh = (np.arange(9) + 0.5) / 9 * ion
    return np.mean([(_cum(t - s) - _cum(t - s - T)) / T for s in sh], axis=0)


def window_fraction(t0, T, ion=0.0):
    """Fraction of the total area that the 20 samples x 60 ns (sum * 60) capture."""
    return float(resp(T_S, t0, T, ion).sum() * DT_S / AREA_NS)


def fit_amp_t0(y, T, sig=1.0, ion=0.0, t0_grid=np.arange(-400.0, 300.0, 5.0)):
    """Least-squares A for each t0 on a grid; returns (A, t0, chi2) of the best t0."""
    best = None
    for t0 in t0_grid:
        r = resp(T_S, t0, T, ion)
        a = float(np.dot(r, y) / np.dot(r, r))
        c = float(np.sum((y - a * r) ** 2) / sig ** 2)
        if best is None or c < best[2]:
            best = (a, t0, c)
    return best
