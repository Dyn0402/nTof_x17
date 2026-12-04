#!/usr/bin/env python3
"""
compare_c4.py -- compare a Geant4 optical model of the n_TOF cell with the cosmic-muon data
of the C4 study (ntof_calorimetry/liquid_salvage.py), cell by cell.

The data: every cosmic muon confirmed by the plastic bar and both wall ends in front of a
liquid cell, with its predicted crossing (u_l, v_l) on the cell face, whether the liquid
fired (lf_on), its PSA amplitude (la, mV) and the track's cos to the arm axis.  There are
no accidental coincidences in this sample (the off-time window never fires).

The model: a scan_ntof.py run, muons thrown over the face at a light yield reduced to
LY_SCAN.  Each simulated muon gets the light collection k of the 1.25 cm square it crossed
(k = sum npe / sum edep over the muons of that square), so its expected photoelectrons are
mu = s * (LY / LY_SCAN) * k * edep, where s is the one free scale (s = 1: 10 000 photons/MeV,
a typical bialkali QE, 90 % collection).  N ~ Poisson(mu), and the pulse amplitude of N
photoelectrons comes from ampmodel.PulseTable: synthetic pulses built from the model's own
photoelectron arrival times and the measured single-photoelectron pulse.  The liquid fires
if the amplitude passes the zero-suppression threshold.

The position of a data muon on the face is an extrapolation with an unknown resolution, so
the simulated muons are assigned to the data's 2.5 cm squares after a Gaussian smearing of
sigma (cm), scanned as a nuisance (--sigma).

Two likelihoods, both profiled over s:
  eff  Bernoulli: did each data muon fire;
  amp  the amplitude of each fired data muon, against the model's fired amplitudes in the
       same 5 cm band along the PMT axis (16 log bins from the threshold to 400 mV).

Frames: A and D lie with the neck horizontal at +u, so cell y = u_l and cell x = -v_l.
C stands with the neck (PMT) up, so cell x = u_l and cell y = v_l.  B has no C4 sample.

    python -m ntof_liquid_study.compare_c4 <scan dir> [config ...] [--arm A,C,D] [--sigma 0,2,4]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import uproot

from ntof_liquid_study.ampmodel import PulseTable

# the C4 table rebuilt on y-up tracks (data/c4_rebuild.py); the shared 2026-10-08 table has v mirrored
C4 = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study' / 'c4' / 'c4' / 'liquid_tagged.parquet'
WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'ntof_liquid_study'
LY_FULL, LY_SCAN = 10000.0, 1000.0
ZS_MV = {'A': 16.0, 'C': 18.0, 'D': 17.0}
CELL_CM = 2.5          # data squares
KCELL_CM = 1.25        # light-collection map
S_GRID = np.exp(np.linspace(np.log(0.01), np.log(10.0), 80))
COS_BINS = np.linspace(0.6, 1.0, 9)
BAND_EDGES = np.array([-22.5, -13.5, -4.5, 4.5, 13.5, 22.5])     # pulse-time bands along the PMT axis
YB = np.arange(-22.5, 22.6, 5.0)                                 # amplitude-likelihood and profile bands
N_PER_CELL = 150
NREP = 12


def data(arm: str) -> pd.DataFrame:
    d = pd.read_parquet(C4)
    d = d[(d['sample'] == 'cosmic') & (d.arm == arm)].copy()
    if arm in 'AD':
        d['x'], d['y'] = -d.v_l / 10.0, d.u_l / 10.0
    else:
        d['x'], d['y'] = d.u_l / 10.0, d.v_l / 10.0
    return d.reset_index(drop=True)


def sim(path: Path) -> pd.DataFrame:
    t = uproot.open(path)['ev'].arrays(['x0', 'y0', 'dz', 'edep', 'npe'], library='pd')
    return t[t.edep > 0.05].reset_index(drop=True)


def idx2(x, y, size, lo=-22.5, n=None):
    n = n or int(round(-2 * lo / size))
    return np.clip(((x - lo) // size).astype(int), 0, n - 1), np.clip(((y - lo) // size).astype(int), 0, n - 1)


def amp_bins(thr):
    return np.concatenate([np.geomspace(thr, 400, 17), [1e9]])


def predict(S: pd.DataFrame, D: pd.DataFrame, arm: str, table: PulseTable, sigma: float, scales=S_GRID, seed=1):
    rng = np.random.default_rng(seed)
    thr = ZS_MV[arm]
    # cos weights: simulated cos -> data cos distribution
    hd, _ = np.histogram(D.cos, COS_BINS)
    hs, _ = np.histogram(S.dz, COS_BINS)
    w_cos = np.where(hs > 0, hd / np.maximum(hs, 1), 0)
    w = w_cos[np.clip(np.digitize(S.dz, COS_BINS) - 1, 0, len(COS_BINS) - 2)]
    # light collection per 1.25 cm square, per simulated muon
    kx, ky = idx2(S.x0.to_numpy(), S.y0.to_numpy(), KCELL_CM)
    key = kx * 1000 + ky
    g = pd.DataFrame(dict(key=key, npe=S.npe, edep=S.edep)).groupby('key').sum()
    k_true = (g.npe / g.edep).reindex(key).to_numpy()
    mu0 = (LY_FULL / LY_SCAN) * k_true * S.edep.to_numpy()
    y_true = S.y0.to_numpy()
    # smeared ("measured") positions -> data squares
    xs = S.x0.to_numpy() + sigma * rng.standard_normal(len(S))
    ys = y_true + sigma * rng.standard_normal(len(S))
    ok = (np.abs(xs) < 22.5) & (np.abs(ys) < 22.5)
    sx, sy = idx2(xs, ys, CELL_CM)
    scell = np.where(ok, sx * 100 + sy, -1)
    dx, dy = idx2(D.x.to_numpy(), D.y.to_numpy(), CELL_CM)
    dcell = dx * 100 + dy
    cells = np.unique(dcell)
    pick, pick_cell = [], []
    for c in cells:
        ii = np.where(scell == c)[0]
        if len(ii) < 10 or w[ii].sum() <= 0:
            continue
        p = w[ii] / w[ii].sum()
        sel = rng.choice(ii, N_PER_CELL, replace=True, p=p)
        pick.append(sel)
        pick_cell.append(np.full(N_PER_CELL, c))
    pick = np.concatenate(pick)
    pick_cell = np.concatenate(pick_cell)
    cmap = {c: i for i, c in enumerate(np.unique(pick_cell))}
    ci = np.array([cmap[c] for c in pick_cell])
    use = np.array([c in cmap for c in dcell])
    dci = np.array([cmap[c] for c in dcell[use]])
    on = D.lf_on.to_numpy()[use].astype(bool)
    la = D.la.to_numpy()[use]
    dyb = np.clip(np.digitize(D.y.to_numpy()[use], YB) - 1, 0, len(YB) - 2)
    ab = amp_bins(thr)
    # repeat each picked muon NREP times
    mu_r = np.repeat(mu0[pick], NREP)
    y_r = np.repeat(y_true[pick], NREP)
    ys_r = np.repeat(ys[pick], NREP)
    c_r = np.repeat(ci, NREP)
    yb_r = np.clip(np.digitize(ys_r, YB) - 1, 0, len(YB) - 2)
    ncell = len(cmap)
    m2_eff = np.zeros(len(scales))
    m2_amp = np.zeros(len(scales))
    store = []
    for j, s in enumerate(scales):
        n = rng.poisson(s * mu_r)
        a = table.sample(y_r, n, rng)
        f = a > thr
        P = np.bincount(c_r, f, ncell) / np.bincount(c_r, None, ncell)
        Pd = np.clip(P[dci], 1e-4, 1 - 1e-4)
        m2_eff[j] = -2 * (on * np.log(Pd) + (~on) * np.log(1 - Pd)).sum()
        # amplitude shape of the fired muons, per 5 cm band
        H = np.zeros((len(YB) - 1, len(ab) - 1))
        for b in range(len(YB) - 1):
            h, _ = np.histogram(a[f & (yb_r == b)], ab)
            H[b] = (h + 0.5) / (h.sum() + 0.5 * len(h))
        ia = np.clip(np.digitize(la[on], ab) - 1, 0, len(ab) - 2)
        m2_amp[j] = -2 * np.log(H[dyb[on], ia]).sum()
        store.append((P, a, f, yb_r))
    tot = m2_eff + m2_amp
    ib = int(np.argmin(tot))
    ie = int(np.argmin(m2_eff))
    P, a, f, ybr = store[ib]
    amp_model_band = np.array([np.median(a[f & (ybr == b)]) if (f & (ybr == b)).sum() > 10 else np.nan
                               for b in range(len(YB) - 1)])
    q_model = np.quantile(a[f], [.1, .25, .5, .75, .9, .97]) if f.any() else np.full(6, np.nan)
    kc = k_true[(np.abs(S.x0) < 5) & (np.abs(S.y0) < 5)]
    return dict(scales=scales, m2_eff=m2_eff, m2_amp=m2_amp, s_best=float(scales[ib]), s_eff=float(scales[ie]),
                m2lnL=float(tot[ib]), m2lnL_eff=float(m2_eff[ib]), m2lnL_amp=float(m2_amp[ib]),
                m2lnL_eff_only=float(m2_eff[ie]),
                p_best=P[dci], on=on, la=la, x=D.x.to_numpy()[use], y=D.y.to_numpy()[use], yband=dyb,
                amp_model_band=amp_model_band, q_model=q_model,
                q_data=np.quantile(la[on], [.1, .25, .5, .75, .9, .97]),
                n_used=int(use.sum()), n_data=len(D), k_centre=float(np.nanmean(kc) * LY_FULL / LY_SCAN),
                mv_per_pe=table.mv_per_pe())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scan')
    ap.add_argument('configs', nargs='*')
    ap.add_argument('--arm', default='A,C,D')
    ap.add_argument('--sigma', default='0,2,4,6')
    ap.add_argument('--out', default=str(WORK / 'compare' / 'all'))
    args = ap.parse_args()
    scan = Path(args.scan)
    cfgs = args.configs or sorted(p.stem for p in scan.glob('*.root'))
    sigmas = [float(x) for x in args.sigma.split(',')]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = out / 'summary_all.csv'
    old = pd.read_csv(summ) if summ.exists() else pd.DataFrame()
    rows = []
    for arm in args.arm.split(','):
        D = data(arm)
        for c in cfgs:
            if arm in 'AD' and c.startswith('C_'):
                continue
            path = scan / f'{c}.root'
            S = sim(path)
            table = PulseTable(path, arm, BAND_EDGES)
            for sg in sigmas:
                r = predict(S, D, arm, table, sg)
                prof = []
                for b, (lo, hi) in enumerate(zip(YB[:-1], YB[1:])):
                    m = r['yband'] == b
                    if m.sum() >= 5:
                        fd = m & r['on']
                        prof.append(dict(arm=arm, config=c, sigma=sg, y=0.5 * (lo + hi), n=int(m.sum()),
                                         eff_data=float(r['on'][m].mean()), eff_model=float(r['p_best'][m].mean()),
                                         amp_data=float(np.median(r['la'][fd])) if fd.sum() >= 3 else np.nan,
                                         amp_model=float(r['amp_model_band'][b])))
                pd.DataFrame(prof).to_csv(out / f'profile_{arm}_{c}_s{sg:g}.csv', index=False)
                np.savez(out / f'fit_{arm}_{c}_s{sg:g}.npz',
                         **{k: v for k, v in r.items() if isinstance(v, np.ndarray)})
                rows.append(dict(arm=arm, config=c, sigma=sg, n=r['n_used'], n_data=r['n_data'],
                                 s_best=r['s_best'], s_eff=r['s_eff'], m2lnL=r['m2lnL'], m2lnL_eff=r['m2lnL_eff'],
                                 m2lnL_amp=r['m2lnL_amp'], m2lnL_eff_only=r['m2lnL_eff_only'],
                                 eff_data=float(r['on'].mean()), eff_model=float(r['p_best'].mean()),
                                 amp_q50_data=r['q_data'][2], amp_q50_model=r['q_model'][2],
                                 amp_q90_data=r['q_data'][4], amp_q90_model=r['q_model'][4],
                                 k_centre=r['k_centre'], mv_per_pe_near=r['mv_per_pe'][-1],
                                 mv_per_pe_far=r['mv_per_pe'][0]))
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    T = pd.DataFrame(rows)
    if len(old):
        keep = ~old.set_index(['arm', 'config', 'sigma']).index.isin(T.set_index(['arm', 'config', 'sigma']).index)
        T = pd.concat([old[keep], T], ignore_index=True)
    T.to_csv(summ, index=False)
    # the best sigma per (arm, config), and the difference to the best config of the arm
    B = T.loc[T.groupby(['arm', 'config']).m2lnL.idxmin()].copy()
    B['d_m2lnL'] = B.m2lnL - B.groupby('arm').m2lnL.transform('min')
    B['d_m2lnL_eff'] = B.m2lnL_eff_only - B.groupby('arm').m2lnL_eff_only.transform('min')
    B = B.sort_values(['arm', 'd_m2lnL'])
    B.to_csv(out / 'summary.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(B[['arm', 'config', 'sigma', 's_best', 'd_m2lnL', 'd_m2lnL_eff', 'm2lnL_eff', 'm2lnL_amp', 'eff_data',
                 'eff_model', 'amp_q50_data', 'amp_q50_model', 'amp_q90_data', 'amp_q90_model', 'k_centre']].round(3))


if __name__ == '__main__':
    main()
