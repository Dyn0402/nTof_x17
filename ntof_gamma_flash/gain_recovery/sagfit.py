"""sagfit.py -- the gain estimator and the cluster bootstrap used by every analysis script.

The track-charge distribution at a given time since the flash is a mixture of the genuine track population and a
low-charge population that is present only early (x = q/q_ref ~ 0.1-0.4, larger after a dedicated pulse).  A median
of the mixture measures the mixture fractions, not the gain.  The estimator therefore uses only x > X_CUT (above
the low population) and compares it with the late-time (40-76 ms) distribution of the same chamber shifted by a
gain factor g, with the truncation applied to the model:

    p(x | g) = T(x/g) / g  /  Z(g),   Z(g) = integral_{X_CUT}^inf T(x/g)/g dx      (T = late-time template)

g is the maximum-likelihood value.  Because the truncation is inside the model, a lower gain that pushes tracks below
X_CUT does not bias g upward (the problem of a median of the truncated sample).  Tracks of one sub-run are correlated,
so uncertainties come from a bootstrap that resamples whole sub-runs.
"""
import numpy as np
import common as C

NB = len(C.LX_EDGES) - 1
LXC = 0.5 * (C.LX_EDGES[1:] + C.LX_EDGES[:-1])
ICUT = int(np.searchsorted(C.LX_EDGES, C.LX_CUT))           # first bin kept
LG_GRID = np.arange(-0.40, 0.2001, 0.002)                   # log10 g scan
SIG = 2.5                                                   # Gaussian smoothing of the template, bins (0.025 dex)


def template(counts_late):
    """Late-time template: the CDF on the bin edges (len NB+1), from a Gaussian-smoothed (sigma SIG bins) histogram."""
    h = counts_late.astype(float)
    k = np.exp(-0.5 * (np.arange(-4 * SIG, 4 * SIG + 1) / SIG) ** 2)
    h = np.convolve(h, k / k.sum(), mode='same')
    return np.concatenate([[0.0], np.cumsum(h)]) / h.sum()


def fit_gain(counts, cdf, return_curve=False, lxcut=None):
    """MLE of log10 g from a histogram `counts` (len NB) against the template CDF.

    Bin k of the data (edges e_k, e_k+1, above the cut) has probability [F(e_k+1 - lg) - F(e_k - lg)] / [1 - F(cut - lg)].
    """
    ic = ICUT if lxcut is None else int(np.searchsorted(C.LX_EDGES, lxcut))
    n = counts[ic:].astype(float)
    if n.sum() < 30:
        return np.nan
    e = C.LX_EDGES[ic:]
    ll = np.empty(len(LG_GRID))
    for i, lg in enumerate(LG_GRID):
        F = np.interp(e - lg, C.LX_EDGES, cdf, left=0.0, right=1.0)
        z = 1.0 - F[0]
        p = np.diff(F)
        ll[i] = -np.inf if z <= 1e-9 else np.sum(n * np.log(np.maximum(p, 1e-12) / z))
    j = int(np.argmax(ll))
    if return_curve:
        return LG_GRID[j], ll
    if 0 < j < len(LG_GRID) - 1:   # parabolic refinement
        a, b, c = ll[j - 1], ll[j], ll[j + 1]
        den = a - 2 * b + c
        if den < 0:
            return LG_GRID[j] + 0.5 * (a - c) / den * 0.002
    return LG_GRID[j]


def hist_cube(df, lxcol='lx'):
    """counts[sidx, tb, pt, bin] for the rows of df (sidx re-indexed over the sub-runs present)."""
    subs = np.unique(df['sidx'].to_numpy())
    si = np.searchsorted(subs, df['sidx'].to_numpy())
    b = np.clip(np.searchsorted(C.LX_EDGES, df[lxcol].to_numpy(), side='right') - 1, 0, NB - 1)
    cube = np.zeros((len(subs), 15, 2, NB), dtype=np.int32)
    np.add.at(cube, (si, df['tb'].to_numpy().astype(int), df['pt'].to_numpy().astype(int), b), 1)
    return cube


def boot_weights(nsub, nboot, seed=1):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, nsub, nsub), minlength=nsub) for _ in range(nboot)])


def gains_with_boot(cube, nboot=200, seed=1, lxcut=None):
    """Gain (log10) per (tb, pt) with bootstrap errors.

    cube: [sub, 15, 2, NB].  The template is the pooled late-time (tb >= LATE bins) distribution, recomputed for each
    bootstrap sample.  Returns lg[15,2], err[15,2], boots[nboot,15,2], n_above_cut[15,2].
    """
    late_bins = [i for i in range(15) if C.T_EDGES[i] >= C.LATE[0] - 1e-9]
    def one(w):
        c = np.tensordot(w, cube, axes=(0, 0))               # [15,2,NB]
        T = template(c[late_bins].sum(axis=(0, 1)))
        return np.array([[fit_gain(c[t, p], T, lxcut=lxcut) for p in range(2)] for t in range(15)])
    w0 = np.ones(cube.shape[0])
    lg = one(w0)
    W = boot_weights(cube.shape[0], nboot, seed)
    boots = np.stack([one(w) for w in W])
    err = np.nanstd(boots, axis=0)
    ic = ICUT if lxcut is None else int(np.searchsorted(C.LX_EDGES, lxcut))
    nab = cube[:, :, :, ic:].sum(axis=(0, 3))
    return lg, err, boots, nab
