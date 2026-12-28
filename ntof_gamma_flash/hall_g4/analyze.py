#!/usr/bin/env python3
"""Reduce the hall_g4 runs: validation, the prompt field at the chambers, origins,
an ionisation estimate, the lead-filter factor, and the station phase space.

    python analyze.py [--tags ours_shielding,ntof_shielding,nopipe_shielding,ours_inclxx]

Writes machine-readable tables to ntof_gamma_flash/hall_g4/results/ and figures to
$WORK_DATA/nTof_x17/gamma_flash/out/hall_g4/. All numbers are per pulse of 8.5e12
protons with the dump (FLUKA) normalisation unless a column says "scaled".

Statistical errors: each source class is a sample of independent primaries; the error
of a total is sqrt(f^2 * (sum_e s_e^2 - (sum_e s_e)^2 / n)) per class (s_e = the sum of
one primary's contributions, f = kept primaries / simulated primaries), added in quadrature.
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
sys.path.insert(0, str(HERE))
from records import REC, SRC, C_CM_NS  # noqa: E402

WORK = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash'
RUNS = WORK / 'hall_g4/runs'
FIG = WORK / 'out/hall_g4'
RES = HERE / 'results'
SRC_SUMMARY = WORK / 'hall_g4/source/source_summary.json'
XS = WORK / 'hall_g4/tables/pb_xs.txt'
OPTICAL = HERE.parent / 'source_terms/results'

PULSE = 8.5e12
OLD_WEIGHTS = 0.5   # the source files of 2026-12-03 were weighted with 50 000 protons per FLUKA run; it is 100 000. Set to 1 for files made since 2026-12-27
TBANDS = [(0, 50), (50, 200), (200, 1000), (1000, 10000), (10000, 100000)]          # ns after the first photon
TB_LAB = ['0-50 ns', '50-200 ns', '200-1000 ns', '1-10 us', '10-100 us']
CELL_R = [10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70]
CELL_Z = [1890, 1910, 1930, 1950, 1970, 1990, 2010]
CH_IR = [2, 3, 4, 5, 6]          # rings 20-45 cm
CH_IZ = [2, 3]                   # 19.3-19.7 m
V_CH_CELLS = np.pi * (45 ** 2 - 20 ** 2) * 40.0      # cm3
CHAMBER_AREA = 1440.0            # cm2
CHAMBER_GAP = 3.0                # cm
W_AR = 26.0e-6                   # MeV per ion pair
GAS = dict(rho=1.703e-3, nH=1.28e19, nC=5.16e18, nAr=2.38e19)   # Ar/iC4H10 95/5, 1 atm, 20 C (per cm3)
CLASS_OF_IDX = {0: 'n0', 1: 'n1', 2: 'n2', 3: 'n3', 4: 'n4', 5: 'g0', 6: 'g1', 7: 'a2', 8: 'a3', 9: 'a4', 10: 'ag'}
PAIRS = {'a2': 'n2', 'a3': 'n3', 'a4': 'n4', 'ag': 'g0'}      # aperture-only class -> full-disk class
R_AP = 3.5


# ----------------------------------------------------------------------------- loading
def load_tag(tag: str):
    """All jobs of one tag. Returns records with extra fields and the per-class event counts."""
    files = sorted(glob.glob(str(RUNS / tag / '*.json')))
    S = json.load(open(SRC_SUMMARY))['classes']
    recs, nev, vols, procs = [], {}, None, []
    slices = {}
    pmap_all = {}
    for f in files:
        j = json.load(open(f))
        cls = Path(f).stem.split('_')[0]
        nev[cls] = nev.get(cls, 0) + j['events']
        slices.setdefault(cls, []).append((j['first'], j['events']))
        if vols is None:
            vols = j['volumes']
        elif vols != j['volumes']:
            raise RuntimeError('volume tables differ within a tag')
        d = np.fromfile(f[:-5] + '.rec', REC)
        # remap process ids to a global list
        lut = np.zeros(max(len(j['processes']), 1), np.int16)
        for i, p in enumerate(j['processes']):
            if p not in pmap_all:
                pmap_all[p] = len(procs)
                procs.append(p)
            lut[i] = pmap_all[p]
        if len(d):
            d['cproc'] = lut[d['cproc']]
        recs.append(d)
    if not recs:
        return None
    d = np.concatenate(recs)
    f_cls = {c: S[c]['n_kept'] / n for c, n in nev.items()}
    cls_id = (d['evt'] // 100_000_000).astype(np.int8)
    fac = np.array([f_cls.get(CLASS_OF_IDX[i], 0.0) for i in range(len(CLASS_OF_IDX))])
    rec_fac = fac[cls_id]
    # combine the aperture stratum (r_disk < 3.5 cm) of a full-disk class with its aperture-only class:
    # weights alpha and 1 - alpha by the number of primaries each put in the stratum
    alpha = {}
    for ac, nc in PAIRS.items():
        if ac in nev and nc in nev:
            src = np.fromfile(WORK / f'hall_g4/source/src_{nc}.bin', SRC)
            n_in = sum(int((src['rdisk'][f0:f0 + n] < R_AP).sum()) for f0, n in slices[nc])
            al = n_in / (n_in + nev[ac])
            alpha[ac] = al
            ia, inn = [k for k, v in CLASS_OF_IDX.items() if v == ac][0], [k for k, v in CLASS_OF_IDX.items() if v == nc][0]
            rec_fac[cls_id == ia] *= (1 - al)
            rec_fac[(cls_id == inn) & (d['rdisk'] < R_AP)] *= al
    out = dict(d=d, cls=cls_id, W=d['w'].astype(np.float64) * rec_fac * OLD_WEIGHTS, nev=nev, f=f_cls, vols=vols, procs=procs,
               tag=tag, alpha=alpha)
    out['trel'] = d['t'].astype(np.float64) - d['z'].astype(np.float64) / C_CM_NS
    out['r'] = np.hypot(d['x'], d['y']).astype(np.float64)
    out['vclass'] = vol_class(vols, d['cvol'], d['vz'])
    out['vclass'][(d['gen'] == 0)] = 'source (uncollided path)'
    fcl = vol_class(vols, d['fvol'], d['fz'])
    fcl[d['fvol'] < 0] = 'none: in-beam, no interaction'
    out['fclass'] = fcl
    out['species'] = species(d['pdg'])
    return out


def vol_class(vols, ids, z):
    names = np.array(vols + ['-'])
    n = names[np.where(ids >= 0, ids, len(vols))]
    out = np.full(len(ids), 'other', dtype=object)
    pre = lambda p: np.char.startswith(n.astype(str), p)  # noqa: E731
    out[pre('Coll_') | pre('Tube_')] = 'collimator'
    out[pre('Plug_') | pre('Pipe_vac_floor') | pre('Pipe_Al_red') | pre('Pipe_Al_floor')] = 'floor plug (Li-poly, lead ring, B-poly)'
    out[pre('Soil') | (pre('Bunker') & (z < 1840))] = 'floor concrete / soil'
    out[pre('Pipe_Al_low') | pre('Pipe_vac_a') | pre('Pipe_vac_b') | pre('Insert_')] = 'lower pipe + lead insert'
    out[pre('Pipe_window_low')] = 'lower window'
    out[pre('Pipe_window_up') | pre('PipeUp_') | pre('PipeBk_')] = 'upper window + pipe'
    out[pre('HallAir') | pre('StationCore') | pre('Cell_') | pre('World')] = 'air'
    out[pre('Bunker') & (z >= 1840) & (z < 2390)] = 'walls'
    out[(pre('Bunker') & (z >= 2390)) | pre('Roof_') | pre('Dump')] = 'roof + dump'
    return out


def species(pdg):
    out = np.full(len(pdg), 'others', dtype=object)
    for code, nm in ((22, 'photon'), (2112, 'neutron'), (2212, 'proton'), (11, 'e-'), (-11, 'e+'), (13, 'mu'), (-13, 'mu'),
                     (211, 'pi+-'), (-211, 'pi+-')):
        out[pdg == code] = nm
    return out


def tally(R, mask, val):
    """Total and statistical error of sum(W * val) over mask."""
    tot, var = 0.0, 0.0
    d = R['d']
    for c in np.unique(R['cls'][mask]):
        m = mask & (R['cls'] == c)
        n = R['nev'][CLASS_OF_IDX[int(c)]]
        x = R['W'][m] * (val[m] if np.ndim(val) else val)
        _, inv = np.unique(d['evt'][m], return_inverse=True)
        s = np.bincount(inv, weights=x)
        tot += s.sum()
        var += max((s * s).sum() - s.sum() ** 2 / n, 0.0)
    return tot, np.sqrt(var)


def fmt(v, e):
    return f'{v:.3g} ± {e:.2g}'


# ----------------------------------------------------------------------------- tables
def chamber_mask(R):
    d = R['d']
    ir, iz = d['id'] % 10, d['id'] // 10
    return (d['kind'] == 2) & np.isin(ir, CH_IR) & np.isin(iz, CH_IZ)


def tband(R, lo, hi):
    return (R['trel'] >= lo) & (R['trel'] < hi)


GROUPS = [('photon', None), ('neutron 0.001-0.05 MeV', (0.001, 0.05)), ('neutron 0.05-1 MeV', (0.05, 1)),
          ('neutron 1-10 MeV', (1, 10)), ('neutron 10-100 MeV', (10, 100)), ('neutron >100 MeV', (100, 1e9)),
          ('proton', None), ('pi+-', None), ('mu', None), ('e-', None), ('e+', None), ('others', None)]


def group_mask(R, g):
    name, rng = g
    sp = R['species']
    E = R['d']['E']
    if name.startswith('neutron'):
        return (sp == 'neutron') & (E >= rng[0]) & (E < rng[1])
    return sp == name


def field_table(R, base):
    """Fluence (per cm2) and energy fluence (MeV/cm2) in the chamber cells by group and time band."""
    d = R['d']
    L = d['L'].astype(np.float64)
    rows = []
    for g in GROUPS:
        gm = base & group_mask(R, g)
        row = dict(group=g[0])
        for (lo, hi), lab in zip(TBANDS, TB_LAB):
            m = gm & tband(R, lo, hi)
            v, e = tally(R, m, L / V_CH_CELLS)
            ve, ee = tally(R, m, L * d['E'] / V_CH_CELLS)
            row[f'phi {lab}'] = v
            row[f'phi_err {lab}'] = e
            row[f'Ephi {lab}'] = ve
            row[f'Ephi_err {lab}'] = ee
        v, e = tally(R, gm & (R['trel'] < 100000), L / V_CH_CELLS)
        row['phi total'], row['phi_err total'] = v, e
        rows.append(row)
    return rows


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(f'{r[k]:.5g}' if isinstance(r[k], float) else str(r[k]) for k in keys) + '\n')


# ----------------------------------------------------------------------------- ionisation estimate
def gas_tables():
    t = np.loadtxt(str(XS) + '.gas')
    return dict(E=t[:, 0], e=t[:, 1], ep=t[:, 2], p=t[:, 3], pi=t[:, 4], mu=t[:, 5], d=t[:, 6], a=t[:, 7], mug=t[:, 8],
                sH=t[:, 9], sC=t[:, 10], sAr=t[:, 11], iC=t[:, 12], iAr=t[:, 13])


def interp(T, key, E):
    return np.exp(np.interp(np.log(np.clip(E, T['E'][0], T['E'][-1])), np.log(T['E']), np.log(np.maximum(T[key], 1e-30))))


def ionisation(R, base, k_gamma=2e-3):
    """Primary electrons per chamber (1440 cm2 x 3 cm Ar/iC4H10) per pulse: an ESTIMATE.

    charged: track length x min(S_restricted(E), E / 3 cm), thresholds for the entrance window
             (e+- 30 keV, p 1.5 MeV, d 2 MeV, alpha and heavier 6 MeV);
    photons: N_tracks = fluence x area x k (k = 1e-3 .. 3e-3 electron tracks per photon), each track
             a 3 cm x 1.4 path of 2.5 keV/cm;
    neutrons: elastic recoils on H (deposit min(E/2, S_p(E/2) x 2 cm)), on C and Ar (recoil energy
             x 0.3 quenching), nonelastic on C/Ar (1 MeV each)."""
    T = gas_tables()
    d = R['d']
    E = d['E'].astype(np.float64)
    L = d['L'].astype(np.float64)
    sp = R['species']
    scale = CHAMBER_AREA * CHAMBER_GAP / V_CH_CELLS          # chamber gas volume / cell volume
    dep = np.zeros(len(d))                                    # MeV per unit weight
    pdg = d['pdg']
    S = np.zeros(len(d))
    S[np.isin(pdg, [11])] = interp(T, 'e', E[np.isin(pdg, [11])])
    S[np.isin(pdg, [-11])] = interp(T, 'ep', E[np.isin(pdg, [-11])])
    S[pdg == 2212] = interp(T, 'p', E[pdg == 2212])
    S[np.isin(pdg, [211, -211, 321, -321])] = interp(T, 'pi', E[np.isin(pdg, [211, -211, 321, -321])])
    S[np.isin(pdg, [13, -13])] = interp(T, 'mu', E[np.isin(pdg, [13, -13])])
    S[pdg == 1000010020] = interp(T, 'd', E[pdg == 1000010020])
    heavy = (pdg > 1000010020) | (pdg == -2212)
    S[heavy] = interp(T, 'a', E[heavy])
    thr = np.zeros(len(d))
    thr[np.isin(pdg, [11, -11])] = 0.03
    thr[pdg == 2212] = 1.5
    thr[pdg == 1000010020] = 2.0
    thr[heavy] = 6.0
    charged = (S > 0) & (E > thr)
    # charged particles born inside the chamber region (in its air) stand for interactions that the chamber's own
    # gas and materials would host: the neutron term below covers the gas, the detector simulation the rest
    rv = np.hypot(d['vx'], d['vy'])
    inside = (rv >= 20) & (rv < 45) & (d['vz'] >= 1930) & (d['vz'] < 1970)
    charged_in = charged & inside
    charged = charged & ~inside
    dep[charged] = L[charged] * np.minimum(S[charged], E[charged] / CHAMBER_GAP)
    dep_in = np.zeros(len(d))
    dep_in[charged_in] = L[charged_in] * np.minimum(S[charged_in], E[charged_in] / CHAMBER_GAP)
    # photons: per unit track length k / gap tracks, each 2.5 keV/cm x 3 cm x 1.4
    ph = sp == 'photon'
    dep[ph] = L[ph] * k_gamma / CHAMBER_GAP * (2.5e-3 * CHAMBER_GAP * 1.4)
    # neutrons
    nn = sp == 'neutron'
    En = E[nn]
    b = 1e-24
    dH = np.minimum(En / 2, interp(T, 'p', En / 2) * 2.0)
    q = 0.3
    dC = En * 2 * 12 / 13 ** 2 / 2 * q
    dAr = En * 2 * 40 / 41 ** 2 / 2 * q
    rate = (GAS['nH'] * interp(T, 'sH', En) * b * dH + GAS['nC'] * interp(T, 'sC', En) * b * dC
            + GAS['nAr'] * interp(T, 'sAr', En) * b * dAr
            + (GAS['nC'] * np.interp(np.log(En), np.log(T['E']), T['iC']) * b
               + GAS['nAr'] * np.interp(np.log(En), np.log(T['E']), T['iAr']) * b) * np.minimum(En, 1.0))
    dep[nn] = L[nn] * rate
    rows = []
    for gname, gm in (('photons (k=%.0e)' % k_gamma, ph), ('neutrons', nn), ('protons', pdg == 2212),
                      ('e+-', np.isin(pdg, [11, -11])), ('pi+-', np.isin(pdg, [211, -211])), ('mu', np.isin(pdg, [13, -13])),
                      ('others charged', charged & ~np.isin(pdg, [2212, 11, -11, 211, -211, 13, -13])),
                      ('all', np.ones(len(d), bool)),
                      ('[excluded] charged born in the region air', charged_in)):
        dd = dep_in if gname.startswith('[excluded]') else dep
        row = dict(species=gname)
        for (lo, hi), lab in zip(TBANDS, TB_LAB):
            v, e = tally(R, base & gm & tband(R, lo, hi), dd * scale / W_AR)
            row[lab], row[lab + ' err'] = v, e
        v, e = tally(R, base & gm & (R['trel'] < 1000), dd * scale / W_AR)
        row['0-1000 ns'], row['0-1000 ns err'] = v, e
        rows.append(row)
    return rows, dep * scale / W_AR


# ----------------------------------------------------------------------------- lead filter
def lead_factor(R, thick_cm=2.0):
    t = np.loadtxt(XS)
    E, mu, st, sne = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
    d = R['d']
    sE = np.clip(d['srcE'].astype(np.float64), E[0], E[-1])
    li = lambda y: np.interp(np.log(sE), np.log(E), y)  # noqa: E731
    is_g = d['src'] == 1
    T_tot = np.where(is_g, np.exp(-li(mu) * thick_cm), np.exp(-li(st) * thick_cm))
    T_rem = np.where(is_g, np.exp(-li(mu) * thick_cm), np.exp(-li(sne) * thick_cm))
    return T_tot, T_rem


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tags', default='ours_shielding,ntof_shielding,nopipe_shielding,ours_inclxx')
    ap.add_argument('--ref', default='ours_shielding')
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    import report  # figures + tables, kept in a separate module
    data = {}
    for tag in a.tags.split(','):
        R = load_tag(tag)
        if R is None:
            print('no data for', tag)
            continue
        print(tag, 'events', R['nev'], 'records', len(R['d']), 'alpha', R['alpha'], flush=True)
        data[tag] = R
    report.run(data, a.ref)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
