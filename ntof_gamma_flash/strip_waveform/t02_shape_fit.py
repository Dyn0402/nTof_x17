#!/usr/bin/env python3
"""Part 2: forward-model fit of the bunch-averaged strip pulse, all 25 plateaus x 2 classes.

Data: for each (plateau, intensity class) the mean of the bunches' traces aligned on
their own PKUP peak, minus a linear baseline fitted to the pre-flash region
(2-11.5 us of the block: the baseline creeps by ~0.08 counts/us, with or without
beam), binned 5 ns on the pulse, 50 ns to +3 us, 500 ns to +16.5 us after PKUP.
Bin errors = bunch-to-bunch standard error of the bin.

Model: shape_model.Model. Free: D(t) (27 bins relative to T_REF, the scintillator
flash onset relative to PKUP), the drift time T at 500/600/700 V, the end smear,
the depth profile rho(z) in NZ bins, the sag k, the AC time constant, and one
sag-free amplitude per plateau (the dedicated/parasitic amplitudes are tied by
their mean PKUP amplitudes).

Variants (--variant):
  uniform   rho uniform (NZ = 1)                         [baseline]
  rho4      rho in 4 depth bins
  dsplit    rho uniform, a separate D(t) for each drift voltage (tests whether the
            structure attributed to D really does not scale with drift velocity)
  nosag     k = 0
  free_ratio   uniform, but ded/par amplitudes free (sag must then explain the
               shapes only, not the ratio)

usage: t02_shape_fit.py [--data DIR] [--variant NAME] [--boot N]
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import least_squares

from common import Aug, data_dir, fig_dir, RESULTS, FC_PER_COUNT_NS_AUG, T_GAMMA_NS
from shape_model import Model, bin_edges_data, rebin, T_LO, T_HI, PC_PER_COUNT_NS

T_REF = -1740.0           # scintillator (wall leak / LIQA-B) 2-10 % edge, ns rel. PKUP (t01)
D_EDGES = np.array([-60, -40, -20, 0, 20, 40, 60, 80, 100, 125, 150, 200, 250, 300, 400, 500,
                    650, 800, 1000, 1250, 1500, 2000, 2500, 3500, 5000, 7000, 10000, 14000, 18000],
                   float)
PRE_LO, PRE_HI = 2000, 11500      # block samples used for the linear baseline


def build_data(A, edges, boot_rng=None):
    """Return list of dicts (plateau, cls, drift, resist, n, pk, y, e) in counts."""
    out = []
    tt = np.arange(30000)
    for i, p in enumerate(A.P):
        for cls in ('ded', 'par'):
            m = np.flatnonzero(A.sel(i, cls) & A.valid)
            if m.size < 5:
                continue
            if boot_rng is not None:
                m = boot_rng.choice(m, m.size, replace=True)
            al = np.empty((m.size, T_HI - T_LO), np.float32)
            for j, b in enumerate(m):
                o = int(A.pk_t[b])
                x = A.dev[b]
                lo = o + T_LO
                seg = np.zeros(T_HI - T_LO, np.float32)
                a0, a1 = max(lo, 0), min(o + T_HI, 30000)
                seg[a0 - lo:a1 - lo] = x[a0:a1]
                al[j] = seg
            mean_pre = A.dev[m].mean(0)
            c = np.polyfit(tt[PRE_LO:PRE_HI], mean_pre[PRE_LO:PRE_HI], 1)
            # baseline in the aligned frame (use the median PKUP time; jitter ~ns)
            o_med = int(np.median(A.pk_t[m]))
            base = np.polyval(c, np.arange(T_LO, T_HI) + o_med)
            al -= base[None, :].astype(np.float32)
            idx = edges - T_LO
            binned = np.add.reduceat(al, idx, axis=1)[:, :-1] / np.diff(edges)[None, :]
            y = binned.mean(0)
            e = binned.std(0, ddof=1) / np.sqrt(m.size)
            out.append(dict(plateau=i, cls=cls, drift=p['drift'], resist=p['resist'],
                            n=int(m.size), pk=float(np.mean(A.pk[m])), y=y, e=e,
                            raw_mean=al.mean(0)))
    return out


class Fit:
    def __init__(self, data, h_t, h, edges, variant='uniform'):
        self.data = data
        self.edges = edges
        self.variant = variant
        self.nz = 4 if 'rho4' in variant else 1
        self.M = Model(h_t, h, T_REF, D_EDGES, nz=self.nz)
        self.nd = self.M.nd
        self.drifts = [700, 600, 500]
        self.nDsets = 3 if 'dsplit' in variant else 1
        self.plats = sorted({d['plateau'] for d in data})
        self.pk_ref = np.median([d['pk'] for d in data])
        self.fixed_u = 9          # D bin [100,125) logit pinned to 0 (softmax gauge)
        self.free_ratio = 'free_ratio' in variant
        self.nosag = 'nosag' in variant
        self.selfsag = 'self' in variant      # add an intensity-independent sag term
        self.gamma = 'gamma' in variant       # amplitude ~ PKUP**gamma
        # parameter layout
        lay = []
        for s in range(self.nDsets):
            lay += [('u', s, j) for j in range(self.nd) if j != self.fixed_u]
        lay += [('T', d) for d in self.drifts]
        lay += [('sig',)]
        lay += [('rho', j) for j in range(1, self.nz)]
        lay += [('logk',), ('logtau',)]
        if self.selfsag:
            lay += [('logks',)]
        if self.gamma:
            lay += [('gamma',)]
        lay += [('logA', p) for p in self.plats]
        if self.free_ratio:
            lay += [('logA_par', p) for p in self.plats]
        self.lay = lay
        self.ix = {k: i for i, k in enumerate(lay)}
        w = np.array([d['e'] for d in data])
        self.w = 1.0 / np.maximum(w, 1e-3)

    def fix_from(self, S):
        """Hold D, T, rho and sig_end at the values of a previous fit (same variant layout for D/rho)."""
        self.fixed = {}
        w = np.array(S['D_weights_0'])
        u = np.log(np.maximum(w, 1e-12) / max(w[self.fixed_u], 1e-12))
        for s_ in range(self.nDsets):
            for j in range(self.nd):
                if j != self.fixed_u:
                    self.fixed[('u', s_, j)] = float(np.clip(u[j], -15, 8))
        for d in self.drifts:
            self.fixed[('T', d)] = S['T_ns'][str(d)]
        self.fixed[('sig',)] = S['sig_end_rel']
        rho = np.array(S['rho'])
        for j in range(1, self.nz):
            self.fixed[('rho', j)] = float(np.log(rho[j] / rho[0]))

    def x0(self):
        x = np.zeros(len(self.lay))
        mid = 0.5 * (D_EDGES[1:] + D_EDGES[:-1])
        u0 = np.where(mid < 300, 0.0, -2.0)
        u0[mid < 0] = -4
        u0[mid > 2000] = -3
        for s in range(self.nDsets):
            for j in range(self.nd):
                if j != self.fixed_u:
                    x[self.ix[('u', s, j)]] = u0[j]
        x[self.ix[('T', 700)]] = 760
        x[self.ix[('T', 600)]] = 830
        x[self.ix[('T', 500)]] = 900
        x[self.ix[('sig',)]] = 0.15
        x[self.ix[('logk',)]] = np.log(5e-4)
        x[self.ix[('logtau',)]] = np.log(8e4)
        if self.selfsag:
            x[self.ix[('logks',)]] = np.log(5e-4)
            x[self.ix[('logk',)]] = np.log(2e-4)
        if self.gamma:
            x[self.ix[('gamma',)]] = 1.0
        for d in self.data:
            q = d['y'] @ np.diff(self.edges) * PC_PER_COUNT_NS
            if d['cls'] == 'ded':
                x[self.ix[('logA', d['plateau'])]] = np.log(max(q, 10) * 1.3 * self.pk_ref / d['pk'])
            elif self.free_ratio:
                x[self.ix[('logA_par', d['plateau'])]] = np.log(max(q, 10) * 1.2)
        return x

    def unpack(self, x):
        P = {}
        Ws = []
        for s in range(self.nDsets):
            u = np.zeros(self.nd)
            for j in range(self.nd):
                if j != self.fixed_u:
                    u[j] = x[self.ix[('u', s, j)]]
            w = np.exp(u - u.max())
            Ws.append(w / w.sum())
        P['w'] = Ws
        P['T'] = {d: x[self.ix[('T', d)]] for d in self.drifts}
        P['sig'] = x[self.ix[('sig',)]]
        r = np.zeros(self.nz)
        for j in range(1, self.nz):
            r[j] = x[self.ix[('rho', j)]]
        P['rho'] = np.exp(r)
        P['k'] = 0.0 if self.nosag else np.exp(x[self.ix[('logk',)]])
        P['tau'] = np.exp(x[self.ix[('logtau',)]])
        P['ks'] = np.exp(x[self.ix[('logks',)]]) if self.selfsag else 0.0
        P['gamma'] = x[self.ix[('gamma',)]] if self.gamma else 1.0
        P['A'] = {p: np.exp(x[self.ix[('logA', p)]]) for p in self.plats}
        if self.free_ratio:
            P['A_par'] = {p: np.exp(x[self.ix[('logA_par', p)]]) for p in self.plats}
        return P

    def amplitude(self, P, d):
        if self.free_ratio and d['cls'] == 'par':
            return P['A_par'][d['plateau']]
        return P['A'][d['plateau']] * (d['pk'] / self.pk_ref) ** P['gamma']

    def predict(self, x, full=False):
        P = self.unpack(x)
        Rs = {}
        out = []
        for d in self.data:
            s = self.drifts.index(d['drift']) if self.nDsets == 3 else 0
            key = (d['drift'], s)
            if key not in Rs:
                Rs[key] = self.M.R(P['w'][s], P['T'][d['drift']], P['rho'], P['sig'])
            Aw = self.amplitude(P, d)
            kap = P['k'] * Aw + P['ks'] * P['A'][d['plateau']]
            sig = self.M.signal(Rs[key], Aw, P['k'], P['tau'], kappa=kap)
            out.append(sig if full else rebin(sig, self.edges))
        return out, P, Rs

    def resid(self, x):
        pr, _, _ = self.predict(x)
        return np.concatenate([(p - d['y']) * w for p, d, w in zip(pr, self.data, self.w)])

    def run(self, x0=None, verbose=1):
        x0 = self.x0() if x0 is None else x0
        lb = np.full(len(x0), -np.inf)
        ub = np.full(len(x0), np.inf)
        for d in self.drifts:
            lb[self.ix[('T', d)]], ub[self.ix[('T', d)]] = 400, 1500
        lb[self.ix[('sig',)]], ub[self.ix[('sig',)]] = 0.005, 1.0
        for k, i in self.ix.items():
            if k[0] == 'u':
                lb[i], ub[i] = -15, 8
            if k[0] == 'rho':
                lb[i], ub[i] = -5, 5
        lb[self.ix[('logtau',)]], ub[self.ix[('logtau',)]] = np.log(5e3), np.log(5e6)
        lb[self.ix[('logk',)]], ub[self.ix[('logk',)]] = np.log(1e-8), np.log(1e-1)
        if self.selfsag:
            lb[self.ix[('logks',)]], ub[self.ix[('logks',)]] = np.log(1e-8), np.log(1e-1)
        if self.gamma:
            lb[self.ix[('gamma',)]], ub[self.ix[('gamma',)]] = 0.5, 1.5
        x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)
        fixed = getattr(self, 'fixed', {})
        if fixed:
            free = np.array([k not in fixed for k in self.lay])
            for k, v in fixed.items():
                x0[self.ix[k]] = v
            xf = x0.copy()

            def fr(z):
                xx = xf.copy()
                xx[free] = z
                return self.resid(xx)
            r = least_squares(fr, x0[free], bounds=(lb[free], ub[free]), x_scale='jac', verbose=verbose,
                              max_nfev=400, diff_step=1e-4)
            xx = xf.copy()
            xx[free] = r.x
            r.x = xx
            J = np.zeros((r.jac.shape[0], len(xx)))
            J[:, free] = r.jac
            r.jac = J
            return r
        r = least_squares(self.resid, x0, bounds=(lb, ub), x_scale='jac', verbose=verbose,
                          max_nfev=400, diff_step=1e-4)
        return r


def summarise(F, r):
    x = r.x
    P = F.unpack(x)
    chi2 = float((r.fun ** 2).sum())
    ndf = int(r.fun.size - len(x))
    out = dict(variant=F.variant, chi2=chi2, ndf=ndf, chi2_ndf=chi2 / ndf,
               T_ns={str(d): float(P['T'][d]) for d in F.drifts},
               v_um_ns={str(d): float(30000.0 / P['T'][d]) for d in F.drifts},
               sig_end_rel=float(P['sig']), rho=[float(v) for v in P['rho'] / P['rho'].mean()],
               k_per_pC=float(P['k']), tau_ac_us=float(P['tau'] / 1e3),
               ks_per_pC=float(P['ks']), gamma=float(P['gamma']), pk_ref=float(F.pk_ref),
               A_pC={str(p): float(P['A'][p]) for p in F.plats},
               d_edges_rel_tref=[float(v) for v in D_EDGES], t_ref_rel_pkup=T_REF)
    for s, w in enumerate(P['w']):
        out[f'D_weights_{s}'] = [float(v) for v in w]
    if F.free_ratio:
        out['A_par_pC'] = {str(p): float(P['A_par'][p]) for p in F.plats}
    # covariance-based errors (Gauss-Newton; scaled by chi2/ndf)
    try:
        J = r.jac
        cov = np.linalg.pinv(J.T @ J) * max(out['chi2_ndf'], 1.0)
        err = np.sqrt(np.clip(np.diag(cov), 0, None))
        out['err'] = {('_'.join(str(v) for v in k)): float(e) for k, e in zip(F.lay, err)}
    except Exception as exc:          # noqa: BLE001
        out['err'] = str(exc)
    return out


def d_fractions(w, edges=D_EDGES, windows=((-60, 50), (50, 400), (400, 1500), (1500, 18000))):
    """Fractions of D in windows of time after T_REF (bins are split proportionally)."""
    out = {}
    for lo, hi in windows:
        f = 0.0
        for j in range(len(w)):
            a, b = edges[j], edges[j + 1]
            ov = max(0.0, min(b, hi) - max(a, lo))
            f += w[j] * ov / (b - a)
        out[f'{lo}_{hi}'] = float(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data')
    ap.add_argument('--variant', default='uniform')
    ap.add_argument('--boot', type=int, default=0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--max-resist', type=int, default=999,
                    help='fit only plateaus with resist voltage <= this (low-gain, nearly sag-free)')
    ap.add_argument('--fix', default=None,
                    help='JSON of a previous fit whose D, T, rho, sig_end are held fixed')
    a = ap.parse_args()
    tag = a.variant + (f'_max{a.max_resist}' if a.max_resist < 999 else '') + ('_fixshape' if a.fix else '')
    D = data_dir(a.data)
    A = Aug(D)
    hz = np.load(RESULTS / 'response_h.npz')
    keep = (hz['t'] >= -50) & (hz['t'] < 250)
    h_t, h = hz['t'][keep], hz['h'][keep]
    edges = bin_edges_data()
    t0 = time.time()
    data = [d for d in build_data(A, edges) if d['resist'] <= a.max_resist]
    print('data built', len(data), 'waveforms', round(time.time() - t0, 1), 's', flush=True)
    F = Fit(data, h_t, h, edges, a.variant)
    if a.fix:
        F.fix_from(json.load(open(a.fix)))
    r = F.run()
    S = summarise(F, r)
    for s in range(F.nDsets):
        S[f'D_fractions_{s}'] = d_fractions(np.array(S[f'D_weights_{s}']))
    print(json.dumps({k: v for k, v in S.items() if k not in ('err', 'A_pC', 'A_par_pC')}, indent=1))
    np.savez(RESULTS / f'shape_fit_{tag}.npz', x=r.x, lay=np.array([str(k) for k in F.lay]),
             edges=edges)
    pr, P, Rs = F.predict(r.x, full=True)
    import pickle
    cache = D / 'cache'
    cache.mkdir(exist_ok=True)
    with open(cache / f'shape_fit_{tag}.pkl', 'wb') as f:
        pickle.dump(dict(data=[{k: v for k, v in d.items()} for d in data], pred=pr,
                         x=r.x, lay=F.lay, edges=edges, summary=S), f)
    # bootstrap over bunches
    if a.boot:
        rng = np.random.default_rng(a.seed)
        boots = []
        for b in range(a.boot):
            db = [d for d in build_data(A, edges, boot_rng=rng) if d['resist'] <= a.max_resist]
            Fb = Fit(db, h_t, h, edges, a.variant)
            if a.fix:
                Fb.fix_from(json.load(open(a.fix)))
            rb = Fb.run(x0=r.x, verbose=0)
            Sb = summarise(Fb, rb)
            Sb['D_fractions_0'] = d_fractions(np.array(Sb['D_weights_0']))
            boots.append({k: Sb[k] for k in ('T_ns', 'sig_end_rel', 'rho', 'k_per_pC', 'ks_per_pC', 'gamma', 'tau_ac_us',
                                             'D_weights_0', 'D_fractions_0', 'chi2_ndf')})
            print('boot', b, json.dumps(Sb['D_fractions_0']), Sb['T_ns'], Sb['k_per_pC'], flush=True)
        S['bootstrap'] = boots
    with open(RESULTS / f'shape_fit_{tag}.json', 'w') as f:
        json.dump(S, f, indent=1)
    print('done', round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
