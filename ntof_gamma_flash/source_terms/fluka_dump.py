#!/usr/bin/env python3
"""In-beam source terms of the flash at our station, from n_TOF's own FLUKA phase space.

What this does
--------------
n_TOF's phase-4 FLUKA simulation of the third-generation spallation target
(`/eos/experiment/ntof/simul/phase4/data_fluka_4.5.1`, 100 000 protons of 20 GeV/c
per run) writes every particle that leaves the target-moderator assembly upward
within 5 degrees of the EAR2 line and inside the 16 cm tube (`EAR2.bin`). The
electromagnetic cascade is transported (`EMF_HI`: electrons above 300 keV,
photons above 100 keV, leading-particle biasing, so photons carry weights).
The dump therefore holds the neutrons AND the photons that feed the EAR2 beam,
with their energy and their time since the proton hit.

This script
  1. counts the species in the dump (is there any charged particle?),
  2. carries neutrons and photons to the station through the EAR2 collimation
     with the optical transport of `ear2_beam.optical_transport` (straight rays,
     each dump particle a point source that emits isotropically inside the dump
     cone), which gives the number in the beam per proton pulse,
  3. adds the flight time, so that every particle has an arrival time at the
     station relative to the first photon,
  4. writes the in-beam spectra and arrival-time profiles of photons and
     neutrons per pulse of 8.5e12 protons (a dedicated pulse).

Run
---
    .venv/bin/python ntof_gamma_flash/source_terms/fluka_dump.py \
        --ps $WORK_DATA/nTof_x17/gamma_flash/fluka/ph4 [--L 19.5]

Fetch the dumps first with ntof_gamma_flash/eosget.py (see README.md).

Limits
------
The transport is optical. It gives the particles that pass every aperture
without touching anything. It does not give what the collimators, the pipe
windows or the beam dump scatter into the hall. The absolute number assumes
isotropic emission inside the 5 degree dump cone; the neutron number is checked
against the measured flux, and the photon number inherits the same assumption.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from ear2_beam.optical_transport import COLLIMATION, DT, X0, Z0  # noqa: E402

C_M_NS = 0.299792458            # m/ns
M_N = 939.565e6                 # eV
PROTONS_PER_RUN = 1.0e5         # 'Total number of primaries run: 100000' in every ntof001.out (was 5e4 until 2026-12-27, README)
PULSE = 8.5e12                  # protons in a dedicated pulse
COS5 = 0.996194698091746        # the dump keeps direction cosines above this
OMEGA_CONE = 2 * np.pi * (1 - COS5)
FLUKA_ID = {1: 'proton', 2: 'antiproton', 3: 'electron', 4: 'positron', 7: 'photon', 8: 'neutron', 9: 'antineutron',
            10: 'mu+', 11: 'mu-', 13: 'pi+', 14: 'pi-', 15: 'K+', 16: 'K-', 23: 'pi0'}


def load(ps_dir: str):
    fs = sorted(glob.glob(f'{ps_dir}/**/*EAR2.bin', recursive=True))
    d = np.concatenate([np.fromfile(f, DT) for f in fs])
    return d, len(fs)


def accepted_fraction(src, coll, L, rmax_cm, n_end, rng, chunk=20000):
    """For each source point: the fraction of a disk of radius rmax at height L that it can see
    through every aperture. Straight rays, as transport.cc."""
    px = (src['x'] - X0).astype(np.float64)
    pz = (src['z'] - Z0).astype(np.float64)
    py = src['y'].astype(np.float64) / 100.0
    C = np.array([c for c in coll if c[2] < L], float)
    frac = np.zeros(len(px))
    for k in range(0, len(px), chunk):
        sl = slice(k, k + chunk)
        n = len(px[sl])
        r = rmax_cm * np.sqrt(rng.random((n, n_end)))
        a = 2 * np.pi * rng.random((n, n_end))
        qx, qz = r * np.cos(a), r * np.sin(a)
        ok = np.ones((n, n_end), bool)
        for cx, cz, D, R in C:
            f = ((D - py[sl]) / (L - py[sl]))[:, None]
            ax = px[sl][:, None] + f * (qx - px[sl][:, None]) - cx
            az = pz[sl][:, None] + f * (qz - pz[sl][:, None]) - cz
            ok &= ax * ax + az * az <= R * R
        frac[sl] = ok.mean(1)
    return frac


def beta_neutron(E_eV):
    g = 1.0 + E_eV / M_N
    return np.sqrt(1.0 - 1.0 / g ** 2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ps', default=os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'),
                                                 'nTof_x17/gamma_flash/fluka/ph4'))
    ap.add_argument('--L', type=float, default=19.5, help='height of the station above the target centre, m')
    ap.add_argument('--variant', default='july2021', choices=sorted(COLLIMATION))
    ap.add_argument('--rmax', type=float, default=4.5, help='radius of the end disk, cm')
    ap.add_argument('--n-end', type=int, default=300)
    ap.add_argument('--out', default=str(HERE / 'results'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    d, nfiles = load(a.ps)
    protons = nfiles * PROTONS_PER_RUN
    scale = PULSE / protons                     # dump weight -> per dedicated pulse
    res = dict(n_files=nfiles, protons_simulated=protons, L_m=a.L, variant=a.variant, pulse_protons=PULSE)

    # 1. species in the dump
    sp = {}
    for ij in np.unique(d['ij']):
        m = d['ij'] == ij
        sp[FLUKA_ID.get(int(ij), f'id{int(ij)}')] = dict(n=int(m.sum()), w=float(d['w'][m].sum()),
                                                         per_proton=float(d['w'][m].sum() / protons))
    res['dump_species'] = sp
    print('species leaving the target toward EAR2 (within 5 deg, r < 16 cm):')
    for k, v in sp.items():
        print(f'  {k:10s} n={v["n"]:>9d}  weight={v["w"]:.4g}  per proton={v["per_proton"]:.3g}')

    # 2. to the station
    E_edges = np.logspace(-2, 10, 12 * 5 + 1)           # eV, 5 per decade
    t_edges = np.concatenate([[0], np.logspace(0, 7.3, 147)])   # ns after the first photon
    spectra = {}
    for name, ij in (('neutron', 8), ('photon', 7)):
        s = d[d['ij'] == ij]
        f = accepted_fraction(s, COLLIMATION[a.variant], a.L, a.rmax, a.n_end, rng)
        py = s['y'].astype(np.float64) / 100.0
        geom = np.pi * a.rmax ** 2 / (100.0 * (a.L - py)) ** 2 / OMEGA_CONE     # solid angle of the disk / cone
        w = s['w'].astype(np.float64) * f * geom * scale                       # in the beam, per pulse
        E = s['E'].astype(np.float64) * 1e9                                    # eV
        beta = beta_neutron(E) if ij == 8 else np.ones(len(E))
        t_arr = s['t'].astype(np.float64) * 1e9 + (a.L - py) / (beta * C_M_NS)  # ns since the proton hit
        t_rel = t_arr - a.L / C_M_NS                                           # relative to a photon from the target centre
        ok = w > 0
        hE, _ = np.histogram(E[ok], E_edges, weights=w[ok])
        ht, _ = np.histogram(np.clip(t_rel[ok], 0, None), t_edges, weights=w[ok])
        htE, _ = np.histogram(np.clip(t_rel[ok], 0, None), t_edges, weights=(w * E)[ok])
        spectra[name] = dict(E=E[ok], t=t_rel[ok], w=w[ok])
        tot = float(w.sum())
        r = dict(in_beam_per_pulse=tot, n_dump=int(len(s)), n_contributing=int(ok.sum()),
                 energy_in_beam_MeV=float((w * E).sum() / 1e6))
        if ij == 8:
            for lo, hi in ((0, 1), (1, 1e3), (1e3, 1e5), (1e5, 1e6), (1e6, 1e7), (1e7, 1e8), (1e8, 2e8), (2e8, 1e11)):
                r[f'E_{lo:g}_{hi:g}_eV'] = float(w[(E >= lo) & (E < hi)].sum())
        else:
            for lo, hi in ((0, 50), (50, 200), (200, 1000), (1e3, 1e4), (1e4, 1e5), (1e5, 1e6), (1e6, 3e7)):
                m = (t_rel >= lo) & (t_rel < hi)
                r[f't_{lo:g}_{hi:g}_ns'] = dict(n=float(w[m].sum()), energy_MeV=float((w * E)[m].sum() / 1e6),
                                                mean_E_MeV=float((w * E)[m].sum() / max(w[m].sum(), 1e-30) / 1e6))
            pr = t_rel < 200
            for lo, hi in ((1e5, 1e6), (1e6, 3e6), (3e6, 1e7), (1e7, 1e8), (1e8, 1e11)):
                r[f'prompt_E_{lo:g}_{hi:g}_eV'] = float(w[pr & (E >= lo) & (E < hi)].sum())
        res[name] = r
        np.savez(out / f'inbeam_{name}.npz', E_edges_eV=E_edges, dN_per_pulse=hE, t_edges_ns=t_edges,
                 dN_dt_per_pulse=ht, dE_dt_eV_per_pulse=htE)
        print(f'{name}: {tot:.3g} in the beam per pulse of {PULSE:.2g} protons '
              f'({int(ok.sum())} dump particles contribute)')
        for k, v in r.items():
            if k.startswith(('E_', 't_', 'prompt_')):
                print('    ', k, v if not isinstance(v, dict) else {kk: float(f'{vv:.3g}') for kk, vv in v.items()})

    # 3. unbinned copy for folding with detector response (energy, arrival time, weight)
    big = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/source_terms'
    big.mkdir(parents=True, exist_ok=True)          # 75 MB: not in the repo
    for name, s in spectra.items():
        np.savez_compressed(big / f'inbeam_{name}_list.npz', E_eV=s['E'].astype(np.float32),
                            t_ns=s['t'].astype(np.float32), w=s['w'].astype(np.float32))
    with open(out / 'fluka_dump_summary.json', 'w') as fjson:
        json.dump(res, fjson, indent=1)
    print('wrote', out / 'fluka_dump_summary.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
