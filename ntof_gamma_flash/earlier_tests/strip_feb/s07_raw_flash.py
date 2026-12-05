#!/usr/bin/env python
"""s07_raw_flash.py -- the flash pulse of the two strip channels of runs 223009 + 223011 (2026-02-25/26,
He/C2H6 96.5/3.5, 6 mm gap, Al frame, B4C target, resist 520 V, drift 1000 V, constant HV).

MGAS1 (card 5 ch 0, 5 V range) and MGAS4 (card 4 ch 3, 0.5 V range) carry two single strips through
external amplifiers (logbook 2026-02-25). MGAS2/MGAS3 (card 0) are shown for reference only.
Every bunch is aligned on its own PKUP peak (t = 0). Classes from the lsaCycle user: ded = TOF_26,
low = TOF_350E10_26, par = EAST_T9_26 or EAST_N_26.

Per channel and class, in 1-ns samples, it computes
  M(t)  the mean pulse (baseline = median of 8.0-11.3 us of the block, i.e. -5.3 to -2.0 us),
  V(t)  the variance across bunches after removing, sample by sample, the part linear in the PKUP amplitude,
        minus the electronic-noise variance measured on the same bunches 6 us before the flash.
For independent deposits of charge q_i at times s_i with a single-deposit response h, M = (lambda<q>) * h and
V = (lambda<q^2>) * h^2 (Campbell). V is blind to any pickup that repeats from bunch to bunch.
Writes results/flash_<run>.npz (M, V per channel/class) and fig/flash_MV_<ch>.png."""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_ext, MV_PER_COUNT, FIG, RES

T_MIN_NS = {223009: 1772045400e9}   # 2026-02-25 19:50 CET: HV logged from 19:47 (DREAM run_111)
WIN = (-3000, 12000)                # ns around the PKUP peak kept for M and V
CLASSES = {'ded': ('TOF_26',), 'low': ('TOF_350E10_26',), 'par': ('EAST_T9_26', 'EAST_N_26')}
RAIL_LO = -32768


def load_aligned(runs, chans=(1, 2, 3, 4)):
    ys, meta = {c: [] for c in chans}, []
    for run in runs:
        d = load_ext(run)
        # beam bunches only: PKUP present and at its usual sample (rejects empty or mis-triggered bunches)
        keep = (d['t_ns'] > T_MIN_NS.get(run, 0)) & (d['pk_amp'] > 5000) & (np.abs(d['pk_t'] - 13342) < 15)
        ref = 13342
        sh = np.round(d['pk_t'] - ref).astype(int)
        for c in chans:
            x = d[f'mg{c}'][:, :29990].astype(np.float32)
            clip = (x <= RAIL_LO + 1).any(1) | (x >= 32766).any(1)
            b = np.median(x[:, 8000:11300], 1)
            y = b[:, None] - x
            out = np.zeros((len(y), WIN[1] - WIN[0]), np.float32)
            for k in np.where(keep)[0]:
                a = ref + sh[k] + WIN[0]
                out[k] = y[k, a:a + WIN[1] - WIN[0]]
            ys[c].append((out[keep], clip[keep]))
        meta.append(dict(run=np.full(keep.sum(), run), user=d['user'][keep], pk_amp=d['pk_amp'][keep],
                         pk_t=d['pk_t'][keep], t_ns=d['t_ns'][keep]))
    Y = {c: np.concatenate([a for a, _ in ys[c]]) for c in chans}
    CL = {c: np.concatenate([b for _, b in ys[c]]) for c in chans}
    M = {k: np.concatenate([m[k] for m in meta]) for k in meta[0]}
    return Y, CL, M


def mean_var(y, A, noise_slice):
    """Mean and PKUP-regressed, noise-subtracted variance per sample."""
    m = y.mean(0)
    a = A - A.mean()
    beta = (a[:, None] * (y - m)).sum(0) / (a ** 2).sum()
    r = y - m - beta[None, :] * a[:, None]
    v = (r ** 2).sum(0) / (len(y) - 2)
    vn = y[:, noise_slice].var(0).mean()
    return m, v - vn, vn, beta


def main():
    runs = [int(a) for a in sys.argv[1:]] or [223009, 223011]
    Y, CL, M = load_aligned(runs)
    t = np.arange(WIN[0], WIN[1])
    ns = slice(0, 1000)          # -3.0 to -2.0 us: before the flash (onset ~ -1.75 us)
    out = {'t': t}
    summ = {}
    for c in (1, 2, 3, 4):
        fig, axs = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
        for cl, users in CLASSES.items():
            s = np.isin(M['user'], users) & ~CL[c]
            if s.sum() < 20:
                continue
            m, v, vn, beta = mean_var(Y[c][s], M['pk_amp'][s], ns)
            out[f'M{c}_{cl}'] = m; out[f'V{c}_{cl}'] = v; out[f'n{c}_{cl}'] = int(s.sum())
            summ[f'MGAS{c}_{cl}'] = dict(n=int(s.sum()), n_clipped_excluded=int((np.isin(M['user'], users) & CL[c]).sum()),
                                         noise_var=float(vn), pk_amp_median=float(np.median(M['pk_amp'][s])))
            axs[0].plot(t, m * MV_PER_COUNT[c], lw=.7, label=f'{cl} ({s.sum()})')
            axs[1].plot(t, v / np.nanmax(v[1000:3000]) * np.nanmax(m[1000:3000]) * MV_PER_COUNT[c], lw=.7, label=f'{cl}')
        axs[0].set_ylabel('M(t), mV (positive = negative-going)'); axs[0].legend(fontsize=8)
        axs[1].set_ylabel('V(t), scaled to M peak'); axs[1].set_xlabel('ns after PKUP peak')
        axs[0].set_xlim(-1900, 0); axs[0].set_title(f'MGAS{c}, runs {runs}')
        for ax in axs: ax.axhline(0, color='gray', lw=.5)
        plt.tight_layout(); plt.savefig(f'{FIG}/flash_MV_MGAS{c}.png', dpi=90); plt.close()
    tag = '_'.join(map(str, runs))
    np.savez(f'{RES}/flash_{tag}.npz', **out)
    json.dump(summ, open(f'{RES}/flash_{tag}_summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
