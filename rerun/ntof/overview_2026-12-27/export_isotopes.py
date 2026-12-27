"""export_isotopes.py PART -- decay curves and energy spectra of the radioactive nuclides for the overview page -> data/iso_PART.json
PART: slow (8Li, 16N, 28Al, muons, beam pauses) | b12 (time fit and energy spectrum) | et (12B and captures separated by energy in every ms).
Uses the saved inputs and the fit code of holistic2 roles lifetime and ref_life ($WORK_DATA/ntof_pass2/holistic2); nothing is refitted with new choices."""
import os, sys, json
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(k, '2')
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); B = os.environ.get('WORK_DATA', '/media/ucla/work') + '/ntof_pass2/holistic2/'; LT, RL = B + 'lifetime', B + 'ref_life'
RR = lambda a: [None if not np.isfinite(x) else float(f'{x:.5g}') for x in np.asarray(a, float).ravel()]
def out_(n, d): json.dump(d, open(f'{HERE}/data/iso_{n}.json', 'w'), separators=(',', ':')); print(n, {k: (len(v) if hasattr(v, '__len__') else v) for k, v in d.items()})
PART = sys.argv[1]; HERE = H; OUTF = f'{HERE}/data/iso_b12.json'
if PART == 'slow':
    os.chdir(LT); sys.path.insert(0, LT); from slow import load, EP, EW
    t, q, span, W = load(); s = np.load('slow_idx.npz')['ok']; tw = W['t'][s]; K = np.load('kernel.npz'); lag = K['lag']; cq = np.r_[0, np.cumsum(q)]; cm = np.r_[0, np.cumsum(q * (t - t[0]))]; F = lambda c, x: c[np.searchsorted(t, x)]
    # proton-weighted mean lag of each bin: pulses come in multiples of 1.2 s, so the bin centre is misleading for the short lags
    tm = np.median(t); q = q.astype(float) * (t > 1e6); cq = np.r_[0, np.cumsum(q)]; cm = np.r_[0, np.cumsum(q * (t - tm))]; ml = []   # reference near the data: a few pulses carry a broken time near 0
    for a, b in zip(lag[:-1], lag[1:]):
        w_ = F(cq, tw - a) - F(cq, tw - b); k = w_ > 1e-3; ml.append(float(((tw - tm)[k] * w_[k] - (F(cm, tw - a) - F(cm, tw - b))[k]).sum() / w_[k].sum()))
    assert all(a <= m <= b for a, m, b in zip(lag[:-1], ml, lag[1:])), ml
    d = dict(windows=int(s.sum()), windows_beam=int(W['on'][s].sum()), lag=RR(lag), mean_lag=RR(ml))
    for n, k in (('al', 'plastic_1.3-2.5_MeV'), ('wall', 'walls_0.11-3_MeV'), ('trig', 'triggers')): d[n] = RR(K[k + '__b']); d[n + '_e'] = RR(np.sqrt(np.diag(K[k + '__C'])))
    S = np.load('mg27_spec.npz'); d.update(EW=RR(EW), EP=RR(EP))
    for i, n in enumerate(('li', 'n', 'al28', 'mg')):
        for w in 'WP': d[f'{n}_{w}'] = RR(S[w][:, 0, i]); d[f'{n}_{w}_e'] = RR(S[w][:, 1, i])
    Pm = np.load('mu2.npz')['P']; g = Pm[(Pm[:, 1] == Pm[:, 2]) & (Pm[:, 4] >= 100) & (Pm[:, 5] >= 150), 3] / 1e3; M = pd.read_csv('mu2.csv'); m = M[(M.stop == 'same bar') & (M.a1 == 100) & (M.a2 == 150) & (M.lo == 600)].iloc[0]
    ed = np.r_[np.arange(.6, 10, .8), np.arange(10.2, 45, 4.9)]; h = np.histogram(g, ed)[0]; w = np.diff(ed); d.update(mu_ed=RR(ed), mu_n=RR(h), mu_tau=float(m.tau), mu_N=float(m.decays), mu_flat=float((h.sum() - m.decays) / w.sum()))
    os.chdir('r2'); sys.path.insert(0, os.getcwd()); from pause import bins, load as pl
    for nm, k, pre in (('6 Aug', 'aug', [2.245, 9.44]), ('29 July', 'jul', [])):
        tt, SP, SW = pl(nm); x, y, e = bins(tt, SW[:, :, :7].sum((1, 2)).astype(float), 12.); hs = pre + [114.]; A = np.c_[np.ones(len(x)), *[2**(-(x - 60) / h_) for h_ in hs]] / e[:, None]; p = np.linalg.pinv(A.T @ A) @ A.T @ (y / e); d[k] = dict(t=RR(x), y=RR(y - p[0]), e=RR(e), half=hs, amp=RR(p[1:]))
    Q = pd.read_csv('slowspec.csv'); d['slow'] = dict(band=list(Q.band), data=RR(Q.data), err=RR(Q.err), mn=RR(Q.Mn_scaled), ar=RR(Q.Ar_scaled), arp=RR(Q.Ar_pred)); out_('slow', d)
if PART == 'b12':
    os.chdir(LT); sys.path.insert(0, LT); import matplotlib; matplotlib.use('Agg'); from lp import *
    src = open('fig_b12.py').read(); a, b = src.index("g=get(L,t0=t0); T=g['T']"), src.index("a=ax[0]; a.plot(tb,o['mu']/f"); tau, e, sy, t0 = np.load('result.npy'); Q = (d.R.q0 + d.R.q1).sum() / 1e3; n = 2; rb = lambda x: x[:len(x)//n*n].reshape(-1, n).sum(1); D = {}
    for nm, X in (('L', L), ('H', H)):
        g = get(X, t0=8.); T = g['T']; y = rb(g['n']); D[nm] = RR(y / (n * .5 * Q)); D[nm + '_e'] = RR(np.sqrt(y) / (n * .5 * Q)); D['t'] = RR((T[:-1:n] + .5)[:len(y)])
    exec(src[a:b]); D.update(tb=RR(tb[::2]), fit=RR((o['mu'] / f)[::2]), b12=RR((P(T, o['tau']) * o['p'][0] * N0 / W / f)[::2]), cap=RR((tail(T, o['p'][4] * 5, T[0]) * o['p'][3] * N0 / 500 / f)[::2]), cos=RR((c * fr / f)[::2]), li=RR((c * (1 - fr) / f)[::2]))
    Z = np.load('spec2_scan.npz'); fs = slice(1, 12); tot = lambda M: sum(M[b] * Z['NET'][b][fs].sum() / M[b][fs].sum() for b in range(8)); D.update(E=RR(Z['EE']), net=RR(Z['NET'].sum(0)), net_e=RR(np.sqrt(Z['VAR'].sum(0))), sim=RR(tot(Z['M'])), sim10=RR(tot(Z['M10']))); json.dump(D, open(OUTF, 'w'), separators=(',', ':')); print('b12', list(D))
if PART == 'et':
    os.chdir(RL); sys.path.insert(0, RL); import matplotlib; matplotlib.use('Agg'); src = open('figs.py').read().split('\n'); code = '\n'.join(l for l in src if l.startswith(('d=prep', 'A=np.stack', 'for j in range', '    y=d[', 'x,e=np.array'))); from et import *
    exec(code); out_('et', dict(t=RR(tm), b12=RR(x[:, 0] * s12), b12_e=RR(e[:, 0] * s12), cap=RR(x[:, 1] * sc), cap_e=RR(e[:, 1] * sc), fit=RR(s12 * expo(T, b['tau']) / dt), tau=float(b['tau'])))
