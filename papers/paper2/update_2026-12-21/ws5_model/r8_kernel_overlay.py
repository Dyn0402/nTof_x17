#!/usr/bin/env python3
"""r8_kernel_overlay.py -- R8 of the Paper II audit (2026-12-21): does the forward model produce the neighbour
fractions of Paper II section 2 (fig. kernel_forms, run71 RAW head-on, chamber E)?

For each head-on plane of the run71 RAW cache (the ws_sps cache, 9-strip windows) we
  1. apply the estimator of rerun/paper1_spsfigs/kernel_job.py to the DATA (lead = brightest uncensored strip with
     its peak in [400, 3000] ADC; a(d) = maximum of strip d within +-4 samples (240 ns) of the lead's peak sample);
  2. fit the plane with the production fit (wft.reco._fit_once: init_guess, global start, LM fitter, t0 free within
     +-180 ns, as the SPS pass does) at the chosen model constants;
  3. build the model waveforms at the fitted (p0, w, t0, q) and apply the same estimator to them, noise-free and with
     Gaussian noise of each strip's own sigma added (the estimator takes a maximum, so noise biases a small neighbour up).
RAW samples that the FEU dropped are exact zeros in the data; the model is zeroed on the same samples before the
estimator, so both see the same holes.

Model arms (--arms): name:sigma0:Dp:rcDy, e.g. "p1:0.30:0.005:2.2e-4" (pass-1 constants, SPS-gas Dp from Magboltz).

    r8_kernel_overlay.py --cache sps_run71_raw700.pkl --bundle E_bundle --health health.json --out r8_raw700.json
"""
import argparse, json, os, pickle, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, REPO)

PITCH = 0.78
OFFS = np.arange(-3, 4)
T_HALF = 4
_EV = None; _ARMS = None; _BAD = None


def estimator(W, pos, good, qlo=400.0, qhi=3000.0, i0=None, tpk=None):
    """kernel_job.one_view: profile a(d)/a(0), d = -3..3. Returns (prof, a0, i0, tpk) or None."""
    afull = np.where(good, W.max(1), -np.inf)
    if i0 is None:
        i0 = int(np.argmax(afull))
        if not (qlo <= afull[i0] <= qhi):
            return None
        tpk = int(np.argmax(W[i0]))
    a = W[:, max(0, tpk - T_HALF):tpk + T_HALF + 1].max(1)
    a0 = a[i0] if a[i0] > 0 else np.nan
    prof = np.full(len(OFFS), np.nan)
    for k, d in enumerate(OFFS):
        j = i0 + d
        if 0 <= j < len(a) and good[j] and abs(abs(pos[j] - pos[i0]) - abs(d) * PITCH) < 0.3 * PITCH:
            prof[k] = a[j] / a0
    return prof, float(W[i0].max()), i0, tpk


def _init(cache, bundle, arms, bad):
    global _EV, _ARMS, _BAD
    from wft.calib import CalibrationBundle
    from wft import model as wm
    _EV = pickle.load(open(cache, 'rb'))
    cal = CalibrationBundle.load(bundle)
    cal.dead, cal.hot = {}, {}                   # bench channel numbering does not apply at H4
    cal.t0_abs, cal.t0_prior_sigma = {}, 0.0     # beam trigger asynchronous: t0 free (sps_reco)
    cal.bow, cal.v_map, cal.w0 = {}, {}, {}
    for k in [k for k in cal.hyper if k.startswith('sigma_p0_prof')]:
        cal.hyper[k] = []
    wm.ZS_CENSOR = True                          # RAW drops are exact zeros: censored (ws_sps, sps_reco)
    wm.use_calibration(cal); wm.set_depth_bins(60); wm.set_nsamp(64)
    _ARMS, _BAD = arms, bad


def one(args):
    eid, views, seed = args
    from wft import model as wm, reco as wr
    e = _EV[eid]; out = {'eid': int(eid)}
    rng = np.random.default_rng(seed)
    for v in views:
        P = {k: np.asarray(x) for k, x in e[v].items()}
        W = P['W'].astype(float); pos = P['pos'].astype(float); ch = P['ch'].astype(int)
        good = ~np.isin(ch, _BAD[v])
        d = estimator(W, pos, good)
        if d is None:
            continue
        prof, a0, i0, tpk = d
        rec = dict(data=prof.tolist(), a0=a0, phase=None, arms={})
        hole = W == 0.0
        noise = np.maximum(P['noise'].astype(float), 3.0)
        for name, (s0, dp, rc) in _ARMS.items():
            hy = dict(wm.HYPER); hy.update(sigma_p0=s0, sigma_p0_x=s0, sigma_p0_y=s0, Dp=dp, rc_D_y=rc, rc_D_x=0.0)
            try:
                r = wr._fit_once(dict(P, W=W), v, hy, None)
            except Exception:
                r = None
            if r is None or r.get('q') is None or not np.isfinite(r['chi2']):
                continue
            Wm = wm.model_waveforms(v, pos, r['p0'], r['w'], r['t0'], np.asarray(r['q'], float), hy)
            Wm[hole] = 0.0
            # the noise-free model on the data's lead strip and peak sample, and the noisy model with its own lead
            m0 = estimator(Wm, pos, good, i0=i0, tpk=int(np.argmax(Wm[i0])))
            Wn = Wm + rng.normal(0, noise[:, None], Wm.shape); Wn[hole] = 0.0
            mn = estimator(Wn, pos, good, qlo=-np.inf, qhi=np.inf)
            # position of the fitted track at the charge centroid, relative to the lead strip (in pitches)
            q = np.asarray(r['q'], float)
            uc = float(np.sum(q * wm.UK) / max(q.sum(), 1e-9))
            xc = r['p0'] + r['w'] * uc
            rec['arms'][name] = dict(clean=m0[0].tolist(), noisy=mn[0].tolist() if mn else None,
                                     chi2=float(r['chi2']), dof=int(r['dof']), t0=float(r['t0']), w=float(r['w']),
                                     phase=float((xc - pos[i0]) / PITCH))
        out[v] = rec
    return out


def summarise(rows, arms):
    S = {}
    for v in 'xy':
        R = [r[v] for r in rows if v in r]
        D = np.array([r['data'] for r in R])

        def ratios(P):
            r1 = np.nanmean(np.concatenate([P[:, 2], P[:, 4]])); r2 = np.nanmean(np.concatenate([P[:, 1], P[:, 5]]))
            r3 = np.nanmean(np.concatenate([P[:, 0], P[:, 6]]))
            return dict(n=int(len(P)), r_pm1=round(float(r1), 4), r_pm2=round(float(r2), 4), r_pm3=round(float(r3), 4),
                        r2_over_r1=round(float(r2 / r1), 4),
                        asym_pm1=round(float(np.nanmean(P[:, 4]) - np.nanmean(P[:, 2])), 4),
                        prof=[round(float(x), 4) for x in np.nanmean(P, 0)])

        def boot(P, n=200):
            rng = np.random.default_rng(1)
            b = [ratios(P[rng.integers(0, len(P), len(P))]) for _ in range(n)]
            return {k: round(float(np.std([x[k] for x in b])), 4) for k in ('r_pm1', 'r_pm2', 'r2_over_r1')}

        S[v] = {'data_all': ratios(D)}
        for name in arms:
            keep = [i for i, r in enumerate(R) if name in r['arms'] and r['arms'][name]['noisy'] is not None]
            if not keep:
                continue
            Dk = D[keep]
            C = np.array([R[i]['arms'][name]['clean'] for i in keep])
            # the noise-free model read on the DATA's lead strip: where the fitted model peaks on another strip (a
            # neighbour ratio above 1) the plane is dropped from the noise-free summary only (counted in n_clean_drop)
            okc = ~(np.nanmax(C, 1) > 1.0001)
            n_drop = int((~okc).sum()); C = C[okc]
            N = np.array([R[i]['arms'][name]['noisy'] for i in keep])
            chi = np.array([R[i]['arms'][name]['chi2'] / max(R[i]['arms'][name]['dof'], 1) for i in keep])
            S[v][name] = dict(data=ratios(Dk), data_err=boot(Dk), model_clean=ratios(C), n_clean_drop=n_drop,
                              data_on_clean_planes=ratios(Dk[okc]), model_noisy=ratios(N),
                              model_noisy_err=boot(N), chi2dof_median=round(float(np.median(chi)), 3))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True); ap.add_argument('--bundle', required=True)
    ap.add_argument('--health', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--nev', type=int, default=800); ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--from-rows', default=None, help='re-summarise a saved <out>_rows.pkl (no fits)')
    ap.add_argument('--arms', nargs='+', default=['p1:0.30:0.005:2.2e-4', 'p1Dp20:0.30:0.020:2.2e-4',
                                                  's35:0.35:0.005:2.2e-4'])
    a = ap.parse_args()
    arms = {}
    for s in a.arms:
        n, s0, dp, rc = s.split(':'); arms[n] = (float(s0), float(dp), float(rc))
    if a.from_rows:
        rows = pickle.load(open(a.from_rows, 'rb'))
        S = summarise(rows, arms)
        J = json.load(open(a.out)); J['summary'] = S; json.dump(J, open(a.out, 'w'), indent=1)
        _print(S, arms); return
    H = json.load(open(a.health)); bad = {v: np.asarray(H[v]['flagged'], int) for v in 'xy'}
    E = pickle.load(open(a.cache, 'rb'))
    tasks = []; n = {'x': 0, 'y': 0}
    for eid in sorted(E):
        vs = []
        for v in 'xy':
            if n[v] >= a.nev or v not in E[eid] or np.shape(E[eid][v]['W'])[0] != 9:
                continue
            W = np.asarray(E[eid][v]['W'], float); ch = np.asarray(E[eid][v]['ch'], int)
            good = ~np.isin(ch, bad[v])
            if estimator(W, np.asarray(E[eid][v]['pos'], float), good) is None:
                continue
            vs.append(v); n[v] += 1
        if vs:
            tasks.append((eid, vs, int(eid) * 7 + 3))
    del E
    print(f'{os.path.basename(a.cache)}: x {n["x"]}, y {n["y"]} planes; arms {arms}', flush=True)
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(a.cache, a.bundle, arms, bad)) as pool:
        rows = list(pool.map(one, tasks, chunksize=4))
    S = summarise(rows, arms)
    json.dump(dict(cache=a.cache, bundle=a.bundle, arms={k: dict(sigma0=s, Dp=d, rc_D_y=r) for k, (s, d, r) in arms.items()},
                   estimator='kernel_job.py: lead in [400,3000] ADC, a(d) = max within +-4 samples of the lead peak',
                   summary=S), open(a.out, 'w'), indent=1)
    pickle.dump(rows, open(a.out.replace('.json', '_rows.pkl'), 'wb'))
    _print(S, arms)


def _print(S, arms):
    for v in 'xy':
        print(v.upper(), 'data(all)', S[v]['data_all'])
        for name in arms:
            if name in S[v]:
                s = S[v][name]
                print(f'  {name:8s} data r1 {s["data"]["r_pm1"]:.3f} r2/r1 {s["data"]["r2_over_r1"]:.3f} | model clean '
                      f'r1 {s["model_clean"]["r_pm1"]:.3f} r2/r1 {s["model_clean"]["r2_over_r1"]:.3f} | noisy r1 '
                      f'{s["model_noisy"]["r_pm1"]:.3f} r2/r1 {s["model_noisy"]["r2_over_r1"]:.3f} asym '
                      f'{s["model_noisy"]["asym_pm1"]:+.3f} (data {s["data"]["asym_pm1"]:+.3f}) chi2/dof {s["chi2dof_median"]}')


if __name__ == '__main__':
    main()
