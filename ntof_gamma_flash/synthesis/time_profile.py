#!/usr/bin/env python3
"""When should the flash charge arrive if neutrons in the beam make it, and when does it arrive?

Prediction: the evaluated Phase-4 EAR2 neutron flux (per pulse, whole beam), times the Geant4 response of a
chamber to a neutron of that energy in the beam (g4/results/neutron_fold.json, capsule in or no target),
with the delay of a neutron of that energy behind a photon over the flight path L = 19.5 m.
Measurement: the deposition-time profile D(t) recovered from the 1 GS/s strip pulse
(strip_waveform/results/shape_fit_<variant>.json), relative to the flash onset in the scintillators.

    .venv/bin/python ntof_gamma_flash/synthesis/time_profile.py
"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/out/synthesis'
L = 19.5
C = 0.299792458
MN = 939.565


def delay_ns(T_MeV):
    g = 1 + np.asarray(T_MeV) / MN
    b = np.sqrt(1 - 1 / g ** 2)
    return L / (b * C) - L / C


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fold = json.load(open(ROOT / 'g4/results/neutron_fold.json'))
    with uproot.open(fold['flux_file']) as f:
        h = f['h_flux_ear2']
        val, edges = h.to_numpy()
    edges_MeV = edges * 1e-6 if edges[-1] > 1e6 else edges      # eV -> MeV
    Ec = np.sqrt(edges_MeV[:-1] * edges_MeV[1:])
    n_bin = val * np.log(edges_MeV[1:] / edges_MeV[:-1]) * 8.5e12 / fold['assumed_protons_per_pulse']
    res = {}
    variants = ['rho4_self_gamma', 'uniform_self_gamma', 'dsplit_self_gamma', 'rho4_gamma_max530']
    meas = {}
    for v in variants:
        p = ROOT / f'strip_waveform/results/shape_fit_{v}.json'
        if p.exists():
            d = json.load(open(p))
            key = 'D_weights_0' if 'D_weights_0' in d else None
            if key:
                meas[v] = (np.array(d['d_edges_rel_tref']), np.array(d[key]))
    d_edges = next(iter(meas.values()))[0]
    bands = [(-60, 50), (50, 400), (400, 1500), (1500, 18000)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for case, col in (('capsule', 'C3'), ('none', 'C0')):
        T = np.array(fold[case]['T_grid_MeV'])
        R = np.array(fold[case]['R_e_per_chamber_per_n'])
        m = (Ec >= T[0]) & (Ec <= T[-1])
        Ri = np.exp(np.interp(np.log(Ec[m]), np.log(T), np.log(R)))
        w = n_bin[m] * Ri
        dt = delay_ns(Ec[m])
        hh, _ = np.histogram(dt, d_edges, weights=w)
        tot = w.sum()
        res[case] = dict(electrons_per_chamber=float(tot),
                         fractions={f'{a}_{b}': float(w[(dt >= a) & (dt < b)].sum() / tot) for a, b in bands},
                         median_delay_ns=float(dt[np.argsort(dt)][np.searchsorted(np.cumsum(w[np.argsort(dt)]), tot / 2)]))
        for a in ax:
            a.stairs(hh / tot / np.diff(d_edges) * 1e3, d_edges, color=col, lw=1.4,
                     label=f'neutrons in the beam only, {"capsule" if case == "capsule" else "no target"}', alpha=0.55)
    # the hall phase space run directly through the chamber model (all species, field and beam)
    import csv
    hp = ROOT / 'g4/results/hall_ps_time_hist.csv'
    if hp.exists():
        rows = list(csv.DictReader(open(hp)))
        for case, col in (('capsule', 'C3'), ('none', 'C0')):
            lo, hi, q = [], [], []
            for r in rows:
                if r['config'] != case:
                    continue
                a0, b0 = float(r['t_lo_ns']), float(r['t_hi_ns'])
                if (r['hist'] == 'fine') or (r['hist'] == 'log' and a0 >= 999.0):
                    lo.append(a0); hi.append(b0); q.append(float(r['e_per_ns_mean']) * (b0 - a0))
            lo, hi, q = map(np.array, (lo, hi, q))
            mid = 0.5 * (lo + hi)
            keep = mid < 1.0e5
            tot = q[keep].sum()
            hh, _ = np.histogram(mid[keep], d_edges, weights=q[keep])
            o = np.argsort(mid); cum = np.cumsum(q[o])
            early = cum[np.searchsorted(mid[o], 400.0)]
            res[f'direct_{case}'] = dict(fractions={f'{a}_{b}': float(q[keep & (mid >= a) & (mid < b)].sum() / tot) for a, b in bands},
                                         t_half_of_first_400ns=float(mid[o][np.searchsorted(cum, 0.5 * early)]),
                                         t_10pct_of_first_400ns=float(mid[o][np.searchsorted(cum, 0.1 * early)]))
            for a in ax:
                a.stairs(hh / tot / np.diff(d_edges) * 1e3, d_edges, color=col, lw=1.4, ls='--',
                         label=f'full simulation (hall field + beam), {"capsule" if case == "capsule" else "no target"}')
    for v, (e, wt) in meas.items():
        frac = wt / wt.sum()
        res[f'measured_{v}'] = {f'{a}_{b}': float(frac[(e[:-1] >= a) & (e[1:] <= b)].sum()) for a, b in bands}
        for a in ax:
            a.stairs(frac / np.diff(e) * 1e3, e, color='k', lw=1.6 if v == variants[0] else 0.6,
                     alpha=1 if v == variants[0] else 0.5, label='measured on the strip (D(t))' if v == variants[0] else None)
    ax[0].set_xlim(-60, 1000); ax[0].set_ylim(0, None)
    ax[1].set_xscale('symlog', linthresh=100); ax[1].set_yscale('log'); ax[1].set_xlim(-60, 18000); ax[1].set_ylim(1e-3, 20)
    for a in ax:
        a.set_xlabel('time after the first photons (ns)'); a.set_ylabel('fraction of the charge per µs'); a.grid(alpha=.3)
    ax[0].legend(fontsize=7)
    top = ax[0].secondary_xaxis('top', functions=(lambda t: t, lambda t: t))
    ticks = [300, 100, 50, 20, 10, 5]
    top.set_xticks([float(delay_ns(t)) for t in ticks]); top.set_xticklabels([str(t) for t in ticks]); top.set_xlabel('neutron energy with this delay (MeV)')
    fig.tight_layout(); fig.savefig(OUT / 'time_profile_vs_inbeam_neutrons.png', dpi=140)
    json.dump(res, open(HERE / 'results/time_profile.json', 'w'), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))


if __name__ == '__main__':
    main()
