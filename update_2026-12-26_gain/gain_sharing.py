#!/usr/bin/env python3
"""gain_sharing.py --cache DIR --out results.json: does the charge sharing depend on the gain? (run 66, chamber E, normal incidence)

Relative gain: the peak of the leading Y strip that is exceeded by a fixed fraction of ALL triggers of a plateau (the beam does not
change), so no threshold or selection enters.
Sharing: kernel_job.py's estimator (a(+-1) = the neighbour's maximum within +-4 samples of the leading strip's peak, over the
leading strip), in fixed bins of the leading strip's peak.  At equal peak the neighbour sits at the same ADC value at every
voltage, so the 4 sigma zero suppression removes the same part of it.
"""
import argparse, glob, json, os, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
DEAD = json.load(open(os.path.join(REPO, 'rerun/channel_layer/det4_sps_h4.json')))
CMBAD = {510, 372}; BINS = [(300, 450), (450, 700), (700, 1100), (1100, 1800), (1800, 3200)]


def prof(P, bad):
    W = np.asarray(P['W'], float); ch = P['ch']; good = ~np.isin(ch, list(bad))
    pk = np.where(good, W.max(1), -1); i = int(np.argmax(pk))
    if i not in (3, 4, 5) or not (good[i - 1] and good[i + 1]):
        return None
    t = int(np.argmax(W[i])); a = W[:, max(0, t - 4):t + 5].max(1)
    r = lambda d: a[i + d] / pk[i] if 0 <= i + d < 9 and good[i + d] else np.nan
    return pk[i], a[i - 1] / pk[i], a[i + 1] / pk[i], r(-2), r(2), float(P['pos'][i])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cache', required=True); ap.add_argument('--out', default=os.path.join(HERE, 'results.json'))
    a = ap.parse_args(); R = {}; rng = np.random.default_rng(1)
    for f in sorted(glob.glob(os.path.join(a.cache, 'r???.pkl'))):
        L = os.path.basename(f)[:-4]; D = pickle.load(open(f, 'rb')); o = dict(triggers=len(D['spectrum']['x']), events=len(D['events']), hot=D['hot'])
        for v in 'xy':
            s = D['spectrum'][v]; o[f'q_{v}'] = {str(p): float(np.quantile(s, 1 - p)) for p in (.01, .02, .03, .05, .07)}
            base = set(DEAD[v]['dead']) | CMBAD | set(D['hot'])
            r = np.array([q for q in (prof(e[v], base | set(e['censor'][v])) for e in D['events'].values()) if q is not None])
            o[v] = {}
            for lo, hi in BINS:
                k = r[(r[:, 0] >= lo) & (r[:, 0] < hi)]
                if len(k) < 60:
                    continue
                m = k[:, 1:3].mean(1); b = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(300)]
                o[v][f'{lo}-{hi}'] = dict(n=len(k), q=float(k[:, 0].mean()), low=float(k[:, 1].mean()), high=float(k[:, 2].mean()), share=float(m.mean()),
                                         err=float(np.std(b)), second=float(np.nanmean(k[:, 3:5])), pos_mean=float(k[:, 5].mean()), pos_sd=float(k[:, 5].std()))
        R[L] = o
    json.dump(R, open(a.out, 'w'), indent=1)
    Ls = sorted(R, reverse=True)
    for v in 'xy':
        print('\n', v, 'gain quantiles'); [print(L, R[L]['triggers'], R[L]['events'], {k: round(q) for k, q in R[L][f'q_{v}'].items()}) for L in Ls]
        for b in BINS:
            n = f'{b[0]}-{b[1]}'; print(n, ' '.join(f"{L}:{R[L][v][n]['share']:.3f}±{R[L][v][n]['err']:.3f}({R[L][v][n]['n']},{R[L][v][n]['q']:.0f})" for L in Ls if n in R[L][v]))


if __name__ == '__main__':
    main()
