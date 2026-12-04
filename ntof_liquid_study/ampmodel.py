#!/usr/bin/env python3
"""
ampmodel.py -- the amplitude of a liquid pulse of N photoelectrons, built from the model's own photon arrival times.

The zero suppression cuts on the pulse AMPLITUDE, and the amplitude of N photoelectrons depends on how spread out in
time they arrive: the scintillator decay, plus the path lengths inside the cell (a reflective cell spreads them, a
dark cell does not).  So the threshold, the fired amplitudes and the area/amplitude relation all depend on the model.

For each configuration and each band of distance to the PMT, we pool the simulated photoelectron times and build a
table of synthetic pulses for N = 1 ... N_MAX photoelectrons: each photoelectron is the measured mean single-
photoelectron pulse (mean_spe of data/spe_tail.py, in mV) scaled by a charge factor (mean 1, rms SPE_REL_SIGMA), at
its time plus a transit-time jitter; the digitiser samples at 1 ns with a random phase and 0.57 mV of noise.  The
amplitude is the highest sample.

    from ntof_liquid_study.ampmodel import PulseTable
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import uproot

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study'
SPE_NPZ = WORK / 'spe' / 'all_t13' / 'spe_tail.npz'
NOISE_MV = 0.57
SPE_REL_SIGMA = 0.5
TTS_NS = 1.0
N_GRID = np.unique(np.concatenate([np.arange(1, 41), np.round(np.geomspace(41, 400, 30)).astype(int)]))
M_PER_N = 300
SPE_T = np.arange(-20, 40)           # mean_spe samples relative to its peak
GRID = np.arange(-30, 90)            # ns, the synthetic record around the first photoelectron


def spe_shape(arm: str) -> np.ndarray:
    s = np.load(SPE_NPZ)[f'LIQ{arm}_mean_spe']
    return s - np.median(s[:10])


PMT_Y_CM = 37.9          # the PMT face in the cell frame: slab half-length 22.4 + funnel 9 + half the 13 cm neck
N_LIQ = 1.49
C_CM_NS = 29.979


def event_times(path: Path, ymin: float, ymax: float) -> list[np.ndarray]:
    """photoelectron times per muon, each shifted by its direct light path to the PMT (pooling muons at different
    distances would otherwise smear the leading edge, which a single event does not have)"""
    t = uproot.open(path)['ev'].arrays(['x0', 'y0', 't'], library='np')
    sel = (t['y0'] >= ymin) & (t['y0'] < ymax)
    d = np.hypot(t['x0'], PMT_Y_CM - t['y0'])
    tdir = d * N_LIQ / C_CM_NS
    return [ti - td for ti, td in zip(t['t'][sel], tdir[sel]) if len(ti)]


class PulseTable:
    """amps[b][i] = M_PER_N synthetic amplitudes (mV) of N_GRID[i] photoelectrons in band b."""

    def __init__(self, path: Path, arm: str, band_edges: np.ndarray, seed: int = 11):
        rng = np.random.default_rng(seed)
        spe = spe_shape(arm)
        self.edges = band_edges
        self.amps = []
        for lo, hi in zip(band_edges[:-1], band_edges[1:]):
            ev = event_times(path, lo, hi)
            pool = np.concatenate(ev) if ev else np.array([0.0])
            pool = pool - np.median(pool)
            self.amps.append(np.array([self._synth(pool, n, spe, rng) for n in N_GRID]))
        self.amps = np.array(self.amps)                     # (nband, nN, M)

    @staticmethod
    def _synth(pool, n, spe, rng):
        M = M_PER_N
        t = rng.choice(pool, (M, n)) + rng.normal(0, TTS_NS, (M, n))
        t = t - t.min(axis=1, keepdims=True)
        q = np.clip(1 + SPE_REL_SIGMA * rng.standard_normal((M, n)), 0.05, None)
        g = GRID[None, None, :] + rng.random((M, 1, 1))     # random sampling phase
        dt = g - t[:, :, None]
        w = (q[:, :, None] * np.interp(dt, SPE_T, spe, left=0, right=0)).sum(axis=1)
        w += rng.normal(0, NOISE_MV, w.shape)
        return w.max(axis=1)

    def sample(self, y: np.ndarray, n: np.ndarray, rng) -> np.ndarray:
        """amplitudes for photoelectron counts n (any shape) of muons at cell y (same shape)"""
        b = np.clip(np.digitize(y, self.edges) - 1, 0, len(self.edges) - 2)
        out = np.zeros(n.shape)
        pos = n > 0
        nn = n[pos]
        i = np.clip(np.searchsorted(N_GRID, nn), 0, len(N_GRID) - 1)
        # beyond N_MAX or between grid points: scale the nearest grid entry
        scale = nn / N_GRID[i]
        out[pos] = self.amps[b[pos], i, rng.integers(0, M_PER_N, nn.shape)] * scale
        out[~pos] = rng.normal(0, NOISE_MV, (~pos).sum()) + 2 * NOISE_MV   # noise maximum, far below any threshold
        return out

    def mv_per_pe(self, n: int = 12) -> np.ndarray:
        """median amplitude per photoelectron at N = n, per band"""
        i = int(np.searchsorted(N_GRID, n))
        return np.median(self.amps[:, i, :], axis=1) / N_GRID[i]
