"""Position along the SiPM-wall bars with one calibration per bar.

The wall of an arm has 4 read-out groups of 4 bars (25 mm wide, 500 mm high); a group is read at its two ends together, so the bar inside the group is not
read out. ln(a1/a2) has an offset that differs between the bars of a group by up to 0.4. The table wall_bars.csv holds, per bar, the offset and the slope of
ln(a1/a2) and of the time difference, fitted on tracks of the chamber. A track is extrapolated to the wall with an error of 12 to 15 mm across the bars (half a
bar), so the bar is given as four weights, not as a number.

    T = load()                                  # the table
    v, e, p = position(T, 'C', grp, a1, a2, t1, t2, run, u=u_wall)   # with a track (u at the wall, mm, same frame as ntof_scint_stack.ana: u_w)
    v, e, p = position(T, 'C', grp, a1, a2, t1, t2, run)             # without a track: four equal weights

grp 0..3; a in mV (detn 2 grp + 1 and 2 grp + 2); t in ns; v in mm in the chamber frame at the wall (+ up), e the expected error, p the four bar weights after
light and time were used. NaN when one end is missing. Use it for unsaturated pulses. The wall gives no absolute height (the offsets contain the gains)."""
import os
import numpy as np, pandas as pd
from scipy.special import ndtr

EDGE0, BAR = -225., 25.
def load(path=None):
    return pd.read_csv(path or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wall_bars.csv'))

def weights(u, grp, sigma):
    lo = EDGE0 + 100. * np.asarray(grp)[:, None] + BAR * np.arange(4); u = np.asarray(u, float)[:, None]
    w = ndtr((lo + BAR - u) / sigma) - ndtr((lo - u) / sigma); s = w.sum(1, keepdims=True)
    return np.where(s > 1e-9, w / np.where(s > 1e-9, s, 1), .25)

def position(T, arm, grp, a1, a2, t1=None, t2=None, run=None, u=None, light=True, time=True):
    grp, a1, a2 = np.atleast_1d(grp).astype(int), np.atleast_1d(a1).astype(float), np.atleast_1d(a2).astype(float); n = len(grp)
    q = T[T.arm == arm].sort_values(['grp', 'bar']); c = {k: q[k].to_numpy(float).reshape(4, 4)[np.clip(grp, 0, 3)] for k in q.columns if k not in ('arm', 'grp', 'bar')}
    w = np.full((n, 4), .25) if u is None else weights(np.atleast_1d(u), grp, c['sigma_u'][:, :1])
    r = np.zeros(n) if run is None else np.atleast_1d(run) - 120.
    with np.errstate(all='ignore'):
        lr = np.log(a1 / a2)[:, None] - c['lr_drift'] * r[:, None]; vl = (lr - c['lr0']) / c['lr_slope']; sl = c['lr_rms'] / abs(c['lr_slope'])
        use_t = time and t1 is not None
        if use_t:
            dt = (np.atleast_1d(t1) - np.atleast_1d(t2)).astype(float)[:, None]; vt = (dt - c['dt0']) / c['dt_slope']; st = c['dt_rms'] / abs(c['dt_slope'])
        if use_t and light:      # two cases per bar: the time is in its narrow core (share dt_core), or in its tail (flat over 60 ns) and only the light counts
            s2 = np.hypot(sl, st) * abs(c['dt_slope']); core = c['dt_core'] * np.exp(-.5 * ((vt - vl) * c['dt_slope'] / s2) ** 2) / s2 / 2.5066; tail = (1 - c['dt_core']) / 60.
            core = np.where(np.isfinite(core), core, 0); wl, wt = sl ** -2., st ** -2.; v2 = (wl * vl + wt * np.nan_to_num(vt)) / (wl + wt)
            w2 = np.concatenate([w * core, w * tail], 1); w2 = w2 / w2.sum(1, keepdims=True); vb = np.concatenate([v2, vl], 1); eb = np.concatenate([(wl + wt) ** -.5, sl], 1); w = w2[:, :4] + w2[:, 4:]
        elif use_t: w2, vb, eb = w, vt, st
        else: w2, vb, eb = w, vl, sl
        v = (w2 * vb).sum(1); e = np.sqrt((w2 * (eb ** 2 + (vb - v[:, None]) ** 2)).sum(1))
    ok = np.isfinite(a1 * a2) & (a1 > 0) & (a2 > 0) & (grp >= 0) & (grp < 4)
    return np.where(ok, v, np.nan), np.where(ok, e, np.nan), w
