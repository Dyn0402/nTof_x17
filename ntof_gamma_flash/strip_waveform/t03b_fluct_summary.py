#!/usr/bin/env python3
"""Summary and figures for the fluctuation analysis (reads results/fluct_224709.json).

  * q_eff and N_eff per plateau and class, raw and sag-corrected;
  * ded vs par: independent deposits give the same q_eff = var/mean in both classes
    (variance proportional to the mean); a common-mode fluctuation gives the same
    1/N_eff = var/mean^2 in both classes;
  * deposit as a fraction of the pulse charge, q_eff / mean, and of the sag-free amplitude;
  * time-resolved: q per 100-ns slice (diagonal), early (first 300 ns) / late / tail;
  * conversion to primary electrons: n_e = q_eff / (G e f), f = 0.85 x 1/2.

Writes results/fluct_summary.json and figures fluct_*.png.

usage: t03b_fluct_summary.py [--data DIR]
"""
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import data_dir, fig_dir, RESULTS

E_PC = 1.602176634e-7
IMG = 0.85 * 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    a = ap.parse_args()
    FIG = fig_dir(data_dir(a.data))
    R = json.load(open(RESULTS / 'fluct_224709.json'))
    G = R['groups']
    SL = R['slices_ns_rel_pkup']
    by = {}
    for g in G:
        by.setdefault((g['drift'], g['resist']), {})[g['cls']] = g

    def qerr(g, key='pulse'):
        # standard error of a variance with n samples, Gaussian approximation
        v = g[key]['var_signal']
        return np.sqrt(2.0 / (g['n'] - 3)) * g[key]['var_after_pk_time'] / g[key]['mean_pC']

    rows = []
    for (dr, rs), d in sorted(by.items()):
        if 'ded' not in d or 'par' not in d:
            continue
        r = dict(drift=dr, resist=rs)
        for c in ('ded', 'par'):
            g = d[c]
            r[c] = dict(n=g['n'], mean=g['pulse']['mean_pC'], q=g['pulse']['q_eff_pC'], dq=float(qerr(g)),
                        q_sc=g['pulse'].get('q_eff_sagcorr_pC'), kappa=g['kappa'],
                        invN=g['pulse']['var_signal'] / g['pulse']['mean_pC'] ** 2,
                        q_all=g['all']['q_eff_pC'])
        r['q_ratio_ded_par'] = r['ded']['q'] / r['par']['q']
        r['invN_ratio_ded_par'] = r['ded']['invN'] / r['par']['invN']
        r['mean_ratio_ded_par'] = r['ded']['mean'] / r['par']['mean']
        rows.append(r)

    # pooled q-ratio over low-gain plateaus (resist <= 530)
    def pooled(key, sel):
        x = np.array([r[key] for r in rows if sel(r)])
        return float(np.exp(np.mean(np.log(x)))), float(np.exp(np.std(np.log(x)) / np.sqrt(len(x)))), len(x)
    low = lambda r: r['resist'] <= 530
    allp = lambda r: True
    summ = dict(
        q_ratio_ded_par_low=pooled('q_ratio_ded_par', low), invN_ratio_ded_par_low=pooled('invN_ratio_ded_par', low),
        mean_ratio_ded_par_low=pooled('mean_ratio_ded_par', low),
        q_ratio_ded_par_all=pooled('q_ratio_ded_par', allp), invN_ratio_ded_par_all=pooled('invN_ratio_ded_par', allp))

    # deposit as a fraction of the pulse: q_eff/mean for the combined ded+par estimate,
    # per plateau; low-gain average
    frac = []
    for r in rows:
        f = (r['ded']['q'] + r['par']['q']) / 2 / ((r['ded']['mean'] + r['par']['mean']) / 2)
        frac.append(f)
        r['q_over_mean_avg'] = f
    fl = np.array([r['q_over_mean_avg'] for r in rows if low(r)])
    # q_eff relative to the ded-mean charge, i.e. one deposit as a fraction of a dedicated pulse
    fd = np.array([r['ded']['q'] / r['ded']['mean'] for r in rows if low(r)])
    summ['deposit_over_ded_pulse_low'] = [float(fd.mean()), float(fd.std() / np.sqrt(fd.size)), int(fd.size)]
    summ['N_eff_ded_low'] = [float((1 / fd).mean()), float((1 / fd).std() / np.sqrt(fd.size))]
    fp = np.array([r['par']['q'] / r['par']['mean'] for r in rows if low(r)])
    summ['deposit_over_par_pulse_low'] = [float(fp.mean()), float(fp.std() / np.sqrt(fp.size)), int(fp.size)]
    summ['N_eff_par_low'] = [float((1 / fp).mean()), float((1 / fp).std() / np.sqrt(fp.size))]
    # sag-corrected
    fds = np.array([r['ded']['q_sc'] / r['ded']['mean'] for r in rows if low(r) and r['ded']['q_sc']])
    summ['deposit_over_ded_pulse_low_sagcorr'] = [float(fds.mean()), float(fds.std() / np.sqrt(fds.size))]
    # same at high gain
    hi = lambda r: r['resist'] >= 555
    fh = np.array([r['ded']['q'] / r['ded']['mean'] for r in rows if hi(r)])
    summ['deposit_over_ded_pulse_high'] = [float(fh.mean()), float(fh.std() / np.sqrt(fh.size)), int(fh.size)]

    # primary electrons for G = 1e3 and 3e3 at the low-gain plateaus (q_eff in pC)
    ql = np.array([0.5 * (r['ded']['q'] + r['par']['q']) for r in rows if low(r)])
    rl = np.array([r['resist'] for r in rows if low(r)])
    summ['q_eff_low_pC'] = dict(zip([f"{r['drift']}/{r['resist']}" for r in rows if low(r)], ql.tolist()))
    conv = {}
    for Gn in (1e3, 3e3):
        conv[f'G={Gn:.0e}'] = {k: float(v / (Gn * E_PC * IMG)) for k, v in summ['q_eff_low_pC'].items()}
    summ['primary_electrons_per_deposit'] = conv
    summ['primary_electrons_symbolic'] = 'n_e = q_eff / (G e 0.425) = q_eff[pC] x 1.47e7 / G'

    # time-resolved: per-slice q (diagonal), early (slices 0-2) vs late (3-14) vs tails
    tr = []
    for g in G:
        if g['resist'] > 530:
            continue
        C = np.array(g['C'])
        mu = np.array(g['mu'])
        out = {}
        for name, idx in (('early_0_300ns', range(0, 3)), ('mid_300_900ns', range(3, 9)),
                          ('late_900_1500ns', range(9, 15)), ('tail_1500_2000ns', [15]),
                          ('tail_2_3us', [16]), ('tail_3_5us', [17])):
            idx = list(idx)
            m = mu[idx].sum()
            v = C[np.ix_(idx, idx)].sum()
            out[name] = v / m if m > 0 else np.nan
        # correlation between the early and late parts (common deposits across slices)
        e, l = list(range(0, 5)), list(range(5, 15))
        cel = C[np.ix_(e, l)].sum() / np.sqrt(C[np.ix_(e, e)].sum() * C[np.ix_(l, l)].sum())
        out['corr_early_late'] = cel
        out.update(drift=g['drift'], resist=g['resist'], cls=g['cls'])
        tr.append(out)
    keys = ['early_0_300ns', 'mid_300_900ns', 'late_900_1500ns', 'tail_1500_2000ns', 'tail_2_3us', 'tail_3_5us',
            'corr_early_late']
    summ['time_resolved_low_gain_median'] = {k: float(np.nanmedian([t[k] for t in tr])) for k in keys}
    summ['time_resolved_low_gain_iqr'] = {k: [float(np.nanpercentile([t[k] for t in tr], 25)),
                                              float(np.nanpercentile([t[k] for t in tr], 75))] for k in keys}
    summ['time_resolved_low_gain_q_over_pulse_q'] = {
        k: float(np.nanmedian([t[k] / by[(t['drift'], t['resist'])][t['cls']]['pulse']['q_eff_pC'] for t in tr]))
        for k in keys[:-1]}
    summ['rows'] = rows
    with open(RESULTS / 'fluct_summary.json', 'w') as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'rows'}, indent=1))

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for dr, mk in ((700, 'o'), (600, 's'), (500, '^')):
        for c, col in (('ded', 'C0'), ('par', 'C1')):
            rr = [r for r in rows if r['drift'] == dr]
            x = [r['resist'] for r in rr]
            ax[0].errorbar(x, [r[c]['q'] for r in rr], [r[c]['dq'] for r in rr], fmt=mk, color=col, ms=4,
                           label=f'{c}, drift {dr} V')
            ax[1].plot(x, [r[c]['q'] / r[c]['mean'] for r in rr], mk, color=col, ms=4)
    ax[0].set_yscale('log')
    ax[0].set_ylabel('q_eff = var / mean (pC), pulse window')
    ax[1].set_yscale('log')
    ax[1].set_ylabel('q_eff / mean pulse charge = 1 / N_eff')
    for r_ in rows:
        pass
    ax[2].plot([r['resist'] for r in rows], [r['q_ratio_ded_par'] for r in rows], 'ko', ms=4,
               label='q_eff(ded) / q_eff(par)')
    ax[2].plot([r['resist'] for r in rows], [r['invN_ratio_ded_par'] for r in rows], 'rs', ms=4,
               label='(1/N_eff)(ded) / (1/N_eff)(par)')
    ax[2].axhline(1, color='k', lw=.6)
    ax[2].axhline(0.5, color='r', ls=':', lw=.8)
    ax[2].set_yscale('log')
    ax[2].set_ylabel('ratio dedicated / parasitic')
    ax[2].legend(fontsize=8, title='independent deposits: black at 1, red at 0.5\ncommon mode: red at 1',
                 title_fontsize=7)
    ax[0].legend(fontsize=7, ncol=2)
    for a_ in ax:
        a_.set_xlabel('resist voltage (V)')
        a_.grid(alpha=.3, which='both')
    fig.tight_layout()
    fig.savefig(FIG / 'fluct_qeff.png', dpi=120)
    plt.close(fig)

    # covariance matrix (correlation) for a low-gain group, and per-slice q
    g = next(g for g in G if g['drift'] == 700 and g['resist'] == 520 and g['cls'] == 'ded')
    C = np.array(g['C'])
    sd = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    im = ax[0].imshow(C / np.outer(sd, sd), vmin=-0.5, vmax=1, cmap='RdBu_r')
    labels = [f'{a_}' for a_, b_ in SL]
    ax[0].set_xticks(range(len(SL)))
    ax[0].set_xticklabels(labels, rotation=90, fontsize=6)
    ax[0].set_yticks(range(len(SL)))
    ax[0].set_yticklabels(labels, fontsize=6)
    ax[0].set_title('Correlation of slice charges, 700/520 V ded\n(noise covariance subtracted, slice start ns rel. PKUP)')
    plt.colorbar(im, ax=ax[0])
    cen = [0.5 * (a_ + b_) for a_, b_ in SL]
    for gg in G:
        if gg['resist'] <= 530:
            q = np.array(gg['q_diag_pC'])
            q = q / gg['pulse']['q_eff_pC']
            ax[1].plot(cen, q, '.-', lw=.5, ms=3, alpha=.5, color='C0' if gg['cls'] == 'ded' else 'C1')
    ax[1].set_xscale('symlog', linthresh=500)
    ax[1].set_yscale('log')
    ax[1].set_xlabel('slice centre (ns after PKUP)')
    ax[1].set_ylabel('var/mean of the slice / q_eff of the whole pulse')
    ax[1].set_title('Time-resolved deposit size, resist <= 530 V (blue ded, orange par)')
    ax[1].grid(alpha=.3, which='both')
    fig.tight_layout()
    fig.savefig(FIG / 'fluct_time_resolved.png', dpi=120)
    plt.close(fig)


if __name__ == '__main__':
    main()
