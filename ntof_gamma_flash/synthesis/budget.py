#!/usr/bin/env python3
"""The charge budget of the flash: measured primary electrons against what each source predicts.

Inputs (all produced by the sub-studies; nothing is typed in here except the two measured charges):
  abs_gain/results/gain_summary.csv              absolute gain of A and C from cosmic muons
  charge_configs/results/comparison_ratios_combined.csv   target in / out, Pb filter
  g4/results/neutron_fold.json                   neutrons in the beam x chamber response (capsule, no target)
  g4/results/response_gas.csv                    response per unit fluence (halo, iso)
  hall_g4/results/chamber_field.json, validation.json     prompt field outside the beam at the chambers
  source_terms/results/fluka_dump_summary.json   prompt photons in the beam

The field of the hall model is folded with the Geant4 chamber response: fluence(species, time band) x response
(species, mean energy). Protons use the track-length estimate fluence x gas volume x dE/dx / W.

    .venv/bin/python ntof_gamma_flash/synthesis/budget.py
"""
from __future__ import annotations
import csv, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = Path(os.environ.get('WORK_DATA', '/media/ucla/work')) / 'nTof_x17/gamma_flash/out/synthesis'
E_CHARGE = 1.602176634e-19
Q_SUPPLY_NC = {'A': 170.0, 'C': 121.0}      # HV-supply charge per pulse of 8.5e12 protons (run_158: 142 / 99 nC at its mean of 7.1e12)
HV_EXCESS = {'A': 1.32, 'C': 1.34}          # +- 0.15: the supply current over the gas-gain charge at the working voltage (holistic4/roles/flashlink)
BENCH_ELECTRONICS = 1.16                   # DREAM electronic gain below nominal on the bench (abs_gain/FINDINGS.md)
GAS_VOLUME_CM3 = 40 * 40 * 3.0
W_EV = 26.0
PROMPT = ['0-50 ns', '50-200 ns', '200-1000 ns']
BANDS = PROMPT + ['1-10 us', '10-100 us']


def proton_e_per_cm(T):
    """Primary electrons per cm of a proton of kinetic energy T (MeV) in argon at 1 atm (Bethe, I = 188 eV)."""
    M, me = 938.272, 0.510999
    g = 1 + T / M; b2 = 1 - 1 / g ** 2
    K = 0.307075 * 18 / 39.948                       # MeV cm2/g
    dedx = K / b2 * (np.log(2 * me * b2 * g * g / 188e-6) - b2)
    return dedx * 1.66e-3 * 1e6 / W_EV                # density of Ar ~1.66e-3 g/cm3


def load_response():
    rows = list(csv.DictReader(open(ROOT / 'g4/results/response_gas.csv')))
    R = {}
    for r in rows:
        if r['geom'] in ('halo', 'iso') and r['q_mean4_per_fluence'] not in ('', 'nan'):
            R.setdefault((r['geom'], r['particle']), []).append((float(r['T_MeV']), float(r['q_mean4_per_fluence'])))
    return {k: np.array(sorted(v)).T for k, v in R.items()}


def interp(R, key, T):
    t, q = R[key]
    return float(np.exp(np.interp(np.log(np.clip(T, t[0], t[-1])), np.log(t), np.log(q))))


def fold_hall(variant, R):
    """Electrons per chamber per pulse (absolute dump normalisation), by species and time band."""
    cf = json.load(open(ROOT / 'hall_g4/results/chamber_field.json'))[variant]
    out = {}
    for g in cf:
        name = g['group']
        for b in BANDS:
            phi, ephi = g.get(f'phi {b}', 0.0), g.get(f'Ephi {b}', 0.0)
            err = g.get(f'phi_err {b}', 0.0)
            if phi <= 0:
                continue
            T = ephi / phi
            if name.startswith('neutron'):
                # 84-100 % of the prompt neutrons go up: the halo response; below 1 MeV only iso exists
                key = ('halo', 'neutron') if T >= 1.0 else ('iso', 'neutron')
                r = interp(R, key, T); sp = 'neutrons'
            elif name == 'photon':
                r = interp(R, ('iso', 'gamma'), T); sp = 'photons'
            elif name == 'proton':
                r = GAS_VOLUME_CM3 * proton_e_per_cm(max(T, 5.0)); sp = 'protons'
            elif name in ('e-', 'e+'):
                r = interp(R, ('halo', 'e-'), T); sp = 'electrons'
            elif name in ('mu', 'pi+-'):
                r = interp(R, ('halo', 'mu-'), max(T, 300.0)); sp = 'pions, muons'
            else:
                continue                                # 'others' (d, t, alpha, ions): no response, left out
            e = out.setdefault(sp, {b2: [0.0, 0.0] for b2 in BANDS})
            e[b][0] += phi * r; e[b][1] = float(np.hypot(e[b][1], err * r))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    # measured
    gain = {r['arm']: r for r in csv.DictReader(open(ROOT / 'abs_gain/results/gain_summary.csv'))}
    ratios = {r[next(iter(r))]: r for r in csv.DictReader(open(ROOT / 'charge_configs/results/comparison_ratios_combined.csv'))}
    res['ratios_file_keys'] = list(ratios)[:12]
    meas = {}
    for arm in ('A', 'C'):
        G = float(gain[arm]['G_mean']) * BENCH_ELECTRONICS
        meas[arm] = dict(G=G, primary_e=Q_SUPPLY_NC[arm] / HV_EXCESS[arm] * 1e-9 / E_CHARGE / G)
    res['measured'] = meas
    target_ratio, target_lo, target_hi = 1.54, 1.04, 2.29          # charge_configs comparison (a)
    res['measured']['target_ratio'] = [target_ratio, target_lo, target_hi]
    A = meas['A']['primary_e']
    res['measured']['A_no_target'] = [A / target_ratio, A / target_hi, A / target_lo]
    # predicted
    fold = json.load(open(ROOT / 'g4/results/neutron_fold.json'))
    cap = fold['capsule']['electrons_per_chamber_per_8.5e12_pulse']
    air = fold['none']['electrons_per_chamber_per_8.5e12_pulse']
    R = load_response()
    val = json.load(open(ROOT / 'hall_g4/results/validation.json'))
    hall = {}
    for variant in json.load(open(ROOT / 'hall_g4/results/chamber_field.json')):
        if variant.startswith('directions'):
            continue
        f = fold_hall(variant, R)
        scale = val.get(variant, val['ours_shielding'])['scale_10_100MeV']
        tot = {sp: sum(v[b][0] for b in PROMPT) for sp, v in f.items()}
        err = {sp: float(np.sqrt(sum(v[b][1] ** 2 for b in PROMPT))) for sp, v in f.items()}
        hall[variant] = dict(by_species_prompt_abs=tot, err=err, total_prompt_abs=sum(tot.values()),
                             scale_to_measured_flux=scale, total_prompt_scaled=sum(tot.values()) * scale,
                             by_band_abs={b: sum(v[b][0] for v in f.values()) for b in BANDS})
    res['hall'] = hall
    ph = json.load(open(ROOT / 'source_terms/results/fluka_dump_summary.json'))['photon']
    n_prompt = ph['t_0_50_ns']['n'] + ph['t_50_200_ns']['n']
    res['inbeam_photons_capsule'] = dict(n_prompt_optical=n_prompt, electrons_upper=n_prompt * 2.0,
                                         note='<= 2 e per photon (1-10 MeV, capsule)')
    ref = hall['ours_shielding']
    res['predicted'] = dict(capsule_inbeam_neutrons=cap, air_inbeam_neutrons_no_hall=air,
                            hall_field_scaled=ref['total_prompt_scaled'], hall_field_abs=ref['total_prompt_abs'],
                            no_target=[ref['total_prompt_scaled'], ref['total_prompt_abs']],
                            with_capsule=[ref['total_prompt_scaled'] + cap, ref['total_prompt_abs'] + cap])
    # the hall phase space run directly through the chamber model (g4/hall_ps_*): the main prediction
    ps = json.load(open(ROOT / 'g4/results/hall_ps_summary.json'))
    sc = ps['scale_to_measured_inbeam_n']
    direct = {'scale': sc}
    for cfg in ('none', 'capsule'):
        c = ps['configs'][cfg]
        direct[cfg] = dict(A_abs=c['chambers']['A']['e'], A_err=c['chambers']['A']['err'],
                           mean_abs=c['chambers']['mean']['e'], mean_err=c['chambers']['mean']['err'],
                           A_hall_abs=c['split_beam']['hall field']['A'],
                           A_inbeam_abs=c['split_beam']['in-beam uncollided']['A'],
                           time_mean_abs={k: v['e'] for k, v in c['split_time'].items()},
                           deposit_by_species=c['deposit_by_species'], deposit_by_origin=c['deposit_by_origin'],
                           entering={k: v['e'] for k, v in c['split_entering'].items()},
                           profile_A=c['profile_A'], bands_A_Y=c['bands']['A Y-view (v bands)'],
                           chambers={k: v['e'] for k, v in c['chambers'].items()})
    res['direct'] = direct
    json.dump(res, open(HERE / 'results/budget.json', 'w'), indent=1)

    # figure: measured against the direct simulation, with and without the capsule
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    y = [3, 2, 1, 0]
    ax.barh(3, A / 1e7, color='0.25', height=0.55)
    ax.errorbar(A / 1e7, 3, xerr=[[0.25 * A / 1e7], [0.35 * A / 1e7]], color='k', capsize=3)
    nt = res['measured']['A_no_target']
    ax.barh(1, nt[0] / 1e7, color='0.6', height=0.55)
    ax.errorbar(nt[0] / 1e7, 1, xerr=[[(nt[0] - nt[1]) / 1e7], [(nt[2] - nt[0]) / 1e7]], color='k', capsize=3)
    for yy, cfg in ((2, 'capsule'), (0, 'none')):
        dd = direct[cfg]
        hs, ib = dd['A_hall_abs'] * sc / 1e7, dd['A_inbeam_abs'] * sc / 1e7
        ax.barh(yy, hs, color='C0', height=0.55, label='field from the collimator, floor, pipe, air' if yy == 2 else None)
        ax.barh(yy, ib, left=hs, color='C3', height=0.55, label='particles in the beam (on the capsule, in the air)' if yy == 2 else None)
        ax.errorbar(hs + ib, yy, xerr=[[0], [dd['A_abs'] / 1e7 - hs - ib]], color='k', capsize=3)
    ax.set_yticks(y); ax.set_yticklabels(['measured, capsule in beam', 'predicted, capsule in beam',
                                          'measured, no target', 'predicted, no target'])
    ax.set_xlabel('primary electrons in chamber A per dedicated pulse (10$^7$)')
    ax.legend(fontsize=8, loc='upper right'); ax.set_ylim(-0.5, 4.6); ax.grid(axis='x', alpha=.3)
    fig.tight_layout(); fig.savefig(OUT / 'budget.png', dpi=140)
    print(json.dumps({k: res[k] for k in ('measured', 'predicted', 'inbeam_photons_capsule')}, indent=1))
    for cfg in ('none', 'capsule'):
        print('direct', cfg, {k: f'{v:.3g}' for k, v in direct[cfg].items() if isinstance(v, float)})
    for v, h in hall.items():
        print(v, {k: f'{x:.3g}' for k, x in h['by_species_prompt_abs'].items()}, f"total {h['total_prompt_abs']:.3g} abs, {h['total_prompt_scaled']:.3g} scaled")


if __name__ == '__main__':
    main()
