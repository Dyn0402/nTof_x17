"""Predictions for the earlier-test configurations from the reduced runs (reduce_config.py).

Primary electrons per chamber per pulse: Q = E_dep / (n_arms * W_gas), W from GasProperties (Garfield++
ICRU values, linear in the mole fraction), with no quenching of nuclear recoils (Geant4 energy
deposit).  A quenched estimate applies a factor per depositing species (QUENCH).  Ratios between
configurations are computed record by record: both configurations transport the same hall records,
so the error of R = X / Y is sqrt(sum_r (x_r - R y_r)^2) / Y, which keeps the correlation between
them.  Absolute numbers are at the hall model's FLUKA normalisation (x 0.43 for the measured
in-beam neutron flux), per pulse of 8.5e12 protons.

Writes results/predictions.csv, results/summary.json, results/<table>.csv and figures in
$WORK_DATA/nTof_x17/gamma_flash/earlier/g4_configs/figures/.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from configs import CONFIGS, arm_index  # noqa: E402
from mip import mixture_w  # noqa: E402

WD = Path(os.environ.get('WORK_DATA', '/media/ucla/work'))
RUNS = WD / 'nTof_x17/gamma_flash/earlier/g4_configs/runs'
FIG = WD / 'nTof_x17/gamma_flash/earlier/g4_configs/figures'
PS = WD / 'nTof_x17/gamma_flash/g4/hall_ps/station_ps.txt'
RES = HERE / 'results'
DZ_EDGES = np.array([0, 0.5, 1, 2, 3.6, 6, 11, 16, 20, 25, 30.01])
DZC_UP = {0: 0.5, 1: 6, 2: 11, 3: 16, 4: 30.01}       # upper edge of each coarse class
SCALE = 0.43      # for hall-model files made before 2026-12-27 (50 000 protons per run, wrong); 0.86 for newer ones
SPECIES_ORDER = ['proton', 'electron', 'alpha', 'd/t/3He', 'heavy recoil', 'local (gamma/neutron step)',
                 'muon/pion', 'other']
# relative charge per unit deposited energy (ionisation yield / electron yield): central, low, high
QUENCH = {'electron': (1, 1, 1), 'muon/pion': (1, 1, 1), 'other': (1, 1, 1),
          'proton': (0.98, 0.95, 1.0), 'd/t/3He': (0.97, 0.93, 1.0), 'alpha': (0.95, 0.85, 1.0),
          'heavy recoil': (0.5, 0.3, 0.7), 'local (gamma/neutron step)': (0.4, 0.2, 1.0)}


# ───────────────────────────── loading
_cache = {}


def load(name):
    if name in _cache:
        return _cache[name]
    d = RUNS / name
    ev = pd.read_parquet(d / 'reduced.parquet').set_index('rec')
    gr = pd.read_parquet(d / 'groups.parquet')
    gr['species'] = gr['species'].astype(str)
    gr['origin'] = gr['origin'].astype(str)
    meta = json.load(open(d / 'meta.json'))
    gas = CONFIGS[name][1]
    norm = 1.0 / (len(arm_index(name)) * mixture_w(gas))        # eV per pulse (arm sum) -> e per chamber
    _cache[name] = dict(ev=ev, gr=gr, meta=meta, gas=gas, norm=norm, arms=arm_index(name))
    return _cache[name]


def available(name):
    return (RUNS / name / 'reduced.parquet').exists()


_ps = None


def ps_labels():
    """entering species and energy class per record index (the shuffled record file)"""
    global _ps
    if _ps is None:
        t = pd.read_csv(PS, sep=r'\s+', comment='#', header=None, usecols=[0, 1, 14], names=['pdg', 'T', 'ib'])
        lab = np.full(len(t), 'other', dtype=object)
        pdg, T = t['pdg'].values, t['T'].values
        lab[pdg == 22] = 'photon'
        lab[np.isin(pdg, (11, -11))] = 'e+-'
        lab[pdg == 2212] = 'proton'
        lab[np.isin(pdg, (211, -211, 111, 13, -13))] = 'pion/muon'
        n = pdg == 2112
        lab[n & (T < 1)] = 'neutron <1 MeV'
        lab[n & (T >= 1) & (T < 10)] = 'neutron 1-10 MeV'
        lab[n & (T >= 10) & (T < 100)] = 'neutron 10-100 MeV'
        lab[n & (T >= 100)] = 'neutron >100 MeV'
        _ps = pd.Series(lab, name='entering')
    return _ps


# ───────────────────────────── per-record charge
def fw(name):
    ib = load(name)['ev']['ib'] == 1
    return pd.Series(np.where(ib, WB, WF), index=ib.index)


def q_drift(name, gap=30.01, active=None, time='all', arm=None, dmin=0.0):
    """per-record primary electrons per chamber in the drift gas with distance from mesh in
    [dmin, gap).  time: all / prompt (< 1 us) / late.  arm: None = mean of the built arms."""
    r = load(name)
    ev = r['ev']
    if arm is not None:
        if time != 'all' or gap < 30 or dmin > 0:
            raise ValueError('per-arm depth bins are not stored')
        return ev[f'E_drift_{arm}'] / mixture_w(r['gas']) * fw(name)
    ks = [k for k in range(len(DZ_EDGES) - 1) if DZ_EDGES[k + 1] <= gap + 1e-6 and DZ_EDGES[k] >= dmin - 1e-6]
    ts = {'all': (0, 1), 'prompt': (0,), 'late': (1,)}[time]
    cols = [f'E_D_t{t}_z{k}' for t in ts for k in ks]
    return ev[cols].sum(1) * r['norm'] * fw(name)


def q_amp(name):
    r = load(name)
    return r['ev'][[f'E_amp_{i}' for i in r['arms']]].sum(1) * r['norm'] * fw(name)


def q_groups(name, gap=30.01, quench=None, by=None, sel=None):
    """per-record charge from the group table (drift gas within gap of the mesh, by coarse class),
    optionally quenched (0 central, 1 low, 2 high) and split by a column (species/origin)."""
    r = load(name)
    g = r['gr']
    g = g[g['dz'].map(lambda c: c >= 0 and DZC_UP[c] <= gap + 1e-6)]
    if sel is not None:
        g = g[sel(g)]
    E = g['E'].astype(float)
    if quench is not None:
        E = E * g['species'].map(lambda s: QUENCH.get(s, (1, 1, 1))[quench])
    E = E * r['norm'] * g['rec'].map(fw(name)).fillna(1.0).values
    if by is None:
        return E.groupby(g['rec']).sum()
    return pd.DataFrame({'rec': g['rec'], by: g[by], 'q': E}).pivot_table(index='rec', columns=by, values='q',
                                                                          aggfunc='sum', fill_value=0.0)


def total(x):
    return float(x.sum())


def err_total(x):
    return float(np.sqrt((x.astype(float) ** 2).sum()))


def ratio(x, y):
    x, y = x.astype(float).align(y.astype(float), fill_value=0.0)
    X, Y = x.sum(), y.sum()
    R = X / Y
    return float(R), float(np.sqrt(((x - R * y) ** 2).sum()) / Y)


def ib_mask(name):
    return load(name)['ev']['ib'] == 1


# ───────────────────────────── tables
ROWS = []
# Rescaled variant (--rescaled): particles in the beam x 0.43 (measured in-beam neutron flux) and the
# hall field x 2.0.  This mix reproduces both July measurements in chamber A: 2.3e7 with no target
# and capsule / no target = 1.5.  Default: FLUKA normalisation for both (WB = WF = 1).
WB, WF, SUF = 1.0, 1.0, ''


def add(block, label, num, den, x, y, note=''):
    R, e = ratio(x, y)
    ROWS.append(dict(block=block, label=label, config=num, reference=den, ratio=R, err=e,
                     Q=total(x), Q_err=err_total(x), Q_ref=total(y), note=note))
    return R, e


def split_beam_field(name, x):
    m = ib_mask(name).reindex(x.index, fill_value=False)
    return x[m], x[~m]


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    S = {}
    have = [n for n in CONFIGS if available(n)]
    print('available:', len(have), 'of', len(CONFIGS))

    # ---------------- absolute numbers for every configuration
    abs_rows = []
    ent = ps_labels()
    for n in have:
        r = load(n)
        q = q_drift(n)
        qb, qf = split_beam_field(n, q)
        qp = q_drift(n, time='prompt')
        gq = [q_groups(n, quench=k) for k in (0, 1, 2)]
        sp = q_groups(n, by='species').sum()
        en = q.groupby(ent.reindex(q.index).values).sum()
        ex = CONFIGS[n][3]
        gact = float(ex[ex.index('--dropin') + 1]) if '--dropin' in ex else 30.01
        qa = q_drift(n, gap=gact)
        row = dict(config=n, description=CONFIGS[n][4], gas=r['gas'], W_eV=mixture_w(r['gas']), active_gap_mm=gact,
                   Q_active=total(qa), Q_active_err=err_total(qa), Q_active_x043=total(qa) * SCALE,
                   Q=total(q), Q_err=err_total(q), Q_x043=total(q) * SCALE,
                   Q_beam=total(qb), Q_field=total(qf), Q_prompt_lt1us=total(qp),
                   Q_amp=total(q_amp(n)), Q_d_lt_0p5mm=total(q_drift(n, gap=0.5)),
                   Q_quenched=total(gq[0]), Q_quenched_low=total(gq[1]), Q_quenched_high=total(gq[2]),
                   records_with_deposit=len(r['ev']))
        for s in SPECIES_ORDER:
            row[f'sp_{s}'] = float(sp.get(s, 0.0))
        for s in ['photon', 'e+-', 'proton', 'neutron <1 MeV', 'neutron 1-10 MeV', 'neutron 10-100 MeV',
                  'neutron >100 MeV', 'pion/muon', 'other']:
            row[f'in_{s}'] = float(en.get(s, 0.0))
        if len(r['arms']) == 4:
            for i, a in zip(range(4), 'DBAC'):
                row[f'Q_{a}'] = total(q_drift(n, arm=i))
        abs_rows.append(row)
    absdf = pd.DataFrame(abs_rows)
    absdf.to_csv(RES / f'absolute{SUF}.csv', index=False, float_format='%.4g')

    def need(*ns):
        return all(available(n) for n in ns)

    # ---------------- 1. drift gap
    gap_rows = []
    for ref, label, drops in (('J_ref', 'ArIso capsule (July 4 chambers)', {6: 'J_drop6', 11: 'J_drop11', 16: 'J_drop16'}),
                              ('J_none', 'ArIso no target (July)', {6: 'J_none_drop6'}),
                              ('F_He_empty_30', 'He/Eth empty capsule (Feb, 1 chamber)',
                               {16: 'F_He_empty_16', 11: 'F_He_empty_11c', 6: 'F_He_empty_6'}),
                              ('F_ArCO2_B4C_30', 'Ar/CO2 B4C (Feb, 1 chamber)', {6: 'F_ArCO2_B4C_6'})):
        if not available(ref):
            continue
        y = q_drift(ref)
        for G in (0.5, 1, 2, 3.6, 6, 11, 16, 20, 25):
            for t in ('all', 'prompt'):
                R, e = add('gap', f'{label}: first {G} mm of the 30 mm gap, {t}', ref, ref,
                           q_drift(ref, gap=G, time=t), q_drift(ref, time=t))
                gap_rows.append(dict(series=label, method='depth cut', gap=G, time=t, ratio=R, err=e))
        for G, dn in drops.items():
            if available(dn):
                for t in ('all', 'prompt'):
                    R, e = add('gap', f'{label}: drop-in cathode at {G} mm, {t}', dn, ref,
                               q_drift(dn, gap=G, time=t), q_drift(ref, time=t))
                    gap_rows.append(dict(series=label, method='drop-in', gap=G, time=t, ratio=R, err=e))
                # charge in the dead gas behind the drop-in, as a check
                add('gap', f'{label}: drop-in {G} mm, charge in the dead gas behind it', dn, ref,
                    q_drift(dn, dmin=G), q_drift(ref))
        add('gap', f'{label}: amplification gap (128-150 um)', ref, ref, q_amp(ref), y)
        add('gap', f'{label}: amp gap + first 0.5 mm', ref, ref, q_amp(ref).add(q_drift(ref, gap=0.5), fill_value=0), y)
    gapdf = pd.DataFrame(gap_rows)
    gapdf.to_csv(RES / f'gap_scan{SUF}.csv', index=False, float_format='%.4g')
    # linear fit Q(G) = a + b G on the depth-cut points 6..30 (all times)
    fits = {}
    for s, sub in gapdf[(gapdf['method'] == 'depth cut') & (gapdf['time'] == 'all')].groupby('series'):
        G = np.r_[sub['gap'].values, 30.0]
        R = np.r_[sub['ratio'].values, 1.0]
        m = G >= 3.6
        b, a = np.polyfit(G[m], R[m], 1)
        fits[s] = dict(offset_fraction_of_30mm=float(a), slope_per_mm=float(b), offset_in_mm_of_gap=float(a / b))
    S['gap_fit'] = fits

    # ---------------- 2. gas
    gas_rows = []
    mip = pd.read_csv(RES / 'mip_primaries.csv').set_index('gas') if (RES / 'mip_primaries.csv').exists() else None
    for tgt, ref in (('capsule', 'J_ref'), ('none', 'J_none')):
        if not available(ref):
            continue
        for g in ['ArIso9010', 'HeEth', 'ArCO2', 'ArCF4', 'ArCF4Iso', 'ArCF4CO2', 'NeIso']:
            n = ref if g == 'ArIso9010' else (f'J_gas_{g}' if tgt == 'capsule' else f'J_none_gas_{g}')
            if not available(n):
                continue
            x, y = q_drift(n), q_drift(ref)
            R, e = add('gas', f'{g} / ArIso9010, {tgt}', n, ref, x, y)
            Rp, ep = ratio(q_drift(n, time='prompt'), q_drift(ref, time='prompt'))
            xb, xf = split_beam_field(n, x)
            yb, yf = split_beam_field(ref, y)
            Rb, eb = ratio(xb, yb)
            Rf, ef = ratio(xf, yf)
            Rq = [ratio(q_groups(n, quench=k), q_groups(ref, quench=k))[0] for k in (0, 1, 2)]
            # quench in this gas, reference kept at central quenching
            Rq_mix = [total(q_groups(n, quench=k)) / total(q_groups(ref, quench=0)) for k in (0, 1, 2)]
            row = dict(target=tgt, gas=g, W_eV=mixture_w(g), Q=total(x), ratio=R, err=e, ratio_prompt=Rp,
                       err_prompt=ep, ratio_beam=Rb, err_beam=eb, ratio_field=Rf, err_field=ef,
                       ratio_quenched_both=Rq[0], ratio_quenched_low=Rq_mix[1], ratio_quenched_high=Rq_mix[2],
                       quench_factor_this_gas=total(q_groups(n, quench=0)) / total(q_groups(n)))
            sp = q_groups(n, by='species').sum()
            tot = sp.sum()
            for s in SPECIES_ORDER:
                row[f'share_{s}'] = float(sp.get(s, 0) / tot)
            if mip is not None:
                row['mip_mean_30mm'] = mip.loc[g, 'mean_30mm']
                row['mip_trunc70_30mm'] = mip.loc[g, 'trunc70_30mm']
                row['flash_over_mip_mean'] = total(x) / mip.loc[g, 'mean_30mm']
                row['flash_over_mip_trunc70'] = total(x) / mip.loc[g, 'trunc70_30mm']
            gas_rows.append(row)
    gasdf = pd.DataFrame(gas_rows)
    if mip is not None and len(gasdf):
        for tgt in gasdf['target'].unique():
            m = gasdf['target'] == tgt
            ref = gasdf[m & (gasdf['gas'] == 'ArIso9010')].iloc[0]
            gasdf.loc[m, 'flash_over_mip_rel_ArIso'] = gasdf.loc[m, 'flash_over_mip_mean'] / ref['flash_over_mip_mean']
            gasdf.loc[m, 'flash_over_mip_rel_ArIso_trunc'] = (gasdf.loc[m, 'flash_over_mip_trunc70']
                                                             / ref['flash_over_mip_trunc70'])
            gasdf.loc[m, 'flash_over_mip_rel_ArIso_err'] = gasdf.loc[m, 'err'] / gasdf.loc[m, 'ratio'] * \
                gasdf.loc[m, 'flash_over_mip_rel_ArIso']
    gasdf.to_csv(RES / f'gas{SUF}.csv', index=False, float_format='%.4g')

    # ---------------- 3. distance
    dist_rows = []
    for tgt, cfgs in (('capsule, Ar/iso', {5: 'E_d5', 20.45: 'E_ref', 55: 'E_d55'}),
                      ('no target, Ar/iso', {5: 'E_none_d5', 20.45: 'E_none', 55: 'E_none_d55'}),
                      ('no target, Ar/CF4/iso (Nov)', {5: 'N_none_d5', 20.45: 'N_none_d20'}),
                      ('B4C, He/Eth, 6 mm, CFRP (Feb)', {20.45: 'F_He_B4C_6c', 55: 'F_He_B4C_6c_d55'}),
                      ('Pb 1 mm, He/Eth, 6 mm, CFRP (Feb)', {20.45: 'F_He_Pb_6c', 55: 'F_He_Pb_6c_d55'})):
        ref = cfgs[20.45]
        if not available(ref):
            continue
        gref = 6 if '6 mm' in tgt else 30.01
        y = q_drift(ref, gap=gref)
        yb, yf = split_beam_field(ref, y)
        for D, n in cfgs.items():
            if not available(n):
                continue
            x = q_drift(n, gap=gref)
            xb, xf = split_beam_field(n, x)
            R, e = add('distance', f'{tgt}: {D} cm / 20 cm', n, ref, x, y)
            Rb, eb = ratio(xb, yb)
            Rf, ef = ratio(xf, yf)
            Rp, ep = ratio(q_drift(n, gap=gref, time='prompt'), q_drift(ref, gap=gref, time='prompt'))
            dist_rows.append(dict(series=tgt, dist_cm=D, Q=total(x), Q_beam=total(xb), Q_field=total(xf),
                                  ratio=R, err=e, ratio_beam=Rb, err_beam=eb, ratio_field=Rf, err_field=ef,
                                  ratio_prompt=Rp, err_prompt=ep))
    distdf = pd.DataFrame(dist_rows)
    distdf.to_csv(RES / f'distance{SUF}.csv', index=False, float_format='%.4g')

    # ---------------- 4. frame
    for num, den, lab in (('J_cframe', 'J_ref', 'CFRP gas frame / Al, capsule'),
                          ('J_cframe_all', 'J_ref', 'CFRP frame+flange+plate / Al, capsule'),
                          ('J_none_cframe', 'J_none', 'CFRP gas frame / Al, no target'),
                          ('F_He_empty_6c', 'F_He_empty_6', 'He/Eth empty 6 mm: CFRP / Al frame')):
        if need(num, den):
            g = 6.0 if '6 mm' in lab else 30.01
            add('frame', lab, num, den, q_drift(num, gap=g), q_drift(den, gap=g))
            add('frame', lab + ' (prompt)', num, den, q_drift(num, gap=g, time='prompt'),
                q_drift(den, gap=g, time='prompt'))
    frame_share = {}
    for n in ('J_ref', 'J_none', 'E_ref', 'E_none', 'F_He_empty_30'):
        if available(n):
            o = q_groups(n, by='origin').sum()
            frame_share[n] = {k: float(v / o.sum()) for k, v in o.sort_values(ascending=False).items()}
    S['origin_share'] = frame_share
    # species x origin for the reference and no target
    for n in ('J_ref', 'J_none'):
        if available(n):
            g = load(n)['gr']
            g = g[g['dz'] >= 0]
            t = (g.assign(q=g['E'].astype(float) * load(n)['norm'] * g['rec'].map(fw(n)).fillna(1.0).values)
                 .pivot_table(index='origin', columns='species', values='q', aggfunc='sum', fill_value=0))
            t.to_csv(RES / f'species_by_origin_{n}{SUF}.csv', float_format='%.4g')

    # ---------------- 5. Al plate
    for num, den, lab in (('E_fplate', 'E_ref', '2 mm Al in front / without, capsule'),
                          ('E_none_fplate', 'E_none', '2 mm Al in front / without, no target'),
                          ('E_bplate', 'E_ref', '2 mm Al behind / without, capsule'),
                          ('M_ArCF4_B4C_fplate', 'F_ArCF4_B4C_30', '2 mm Al in front / without, Ar/CF4, B4C'),
                          ('M_ArCF4_B4C_bplate', 'F_ArCF4_B4C_30', '2 mm Al behind / without, Ar/CF4, B4C')):
        if need(num, den):
            add('Al plate', lab, num, den, q_drift(num), q_drift(den))
            add('Al plate', lab + ' (prompt)', num, den, q_drift(num, time='prompt'), q_drift(den, time='prompt'))
            xb, xf = split_beam_field(num, q_drift(num))
            yb, yf = split_beam_field(den, q_drift(den))
            add('Al plate', lab + ' (beam part)', num, den, xb, yb)
            add('Al plate', lab + ' (hall-field part)', num, den, xf, yf)

    # ---------------- 6. targets
    for num in ('J_none', 'J_empty', 'J_Pb1', 'J_B4C'):
        if need(num, 'J_ref'):
            add('target', f'{num} / 3He capsule', num, 'J_ref', q_drift(num), q_drift('J_ref'))
    for num in ('J_ref', 'J_empty', 'J_Pb1', 'J_B4C'):
        if need(num, 'J_none'):
            add('target', f'{num} / no target', num, 'J_none', q_drift(num), q_drift('J_none'))
            add('target', f'{num} / no target (prompt)', num, 'J_none', q_drift(num, time='prompt'),
                q_drift('J_none', time='prompt'))
            add('target', f'{num} / no target (late, >= 1 us)', num, 'J_none', q_drift(num, time='late'),
                q_drift('J_none', time='late'))
    for num in ('F_He_empty_30', 'F_He_B4C_30'):
        if need(num, 'F_He_none_30'):
            add('target', f'He/Eth: {num} / no target', num, 'F_He_none_30', q_drift(num), q_drift('F_He_none_30'))
            add('target', f'He/Eth: {num} / no target (late)', num, 'F_He_none_30', q_drift(num, time='late'),
                q_drift('F_He_none_30', time='late'))
    if need('F_He_Pb_6c', 'F_He_B4C_6c'):
        add('target', 'He/Eth 6 mm CFRP: Pb / B4C', 'F_He_Pb_6c', 'F_He_B4C_6c', q_drift('F_He_Pb_6c', gap=6),
            q_drift('F_He_B4C_6c', gap=6))
    if need('F_He_B4C_6c', 'F_He_empty_6c'):
        add('target', 'He/Eth 6 mm CFRP: B4C / empty capsule', 'F_He_B4C_6c', 'F_He_empty_6c',
            q_drift('F_He_B4C_6c', gap=6), q_drift('F_He_empty_6c', gap=6))

    # ---------------- geometry checks
    if need('E_ref', 'J_ref'):
        add('check', 'one chamber, MM only / July 4 chambers (chamber A), capsule', 'E_ref', 'J_ref',
            q_drift('E_ref'), q_drift('J_ref', arm=2))
    if need('E_none', 'J_none'):
        add('check', 'one chamber, MM only / July 4 chambers (chamber A), no target', 'E_none', 'J_none',
            q_drift('E_none'), q_drift('J_none', arm=2))

    # ---------------- independent-sample check: 40 uses per record against 160
    L40 = WD / 'nTof_x17/gamma_flash/earlier/g4_configs/runs_L40'
    chk = []
    for d in sorted(L40.glob('*/reduced.parquet')):
        n = d.parent.name
        if not available(n):
            continue
        ev40 = pd.read_parquet(d).set_index('rec')
        r = load(n)
        q40 = ev40[[c for c in ev40.columns if c.startswith('E_D_')]].sum(1) * r['norm']
        q160 = q_drift(n)
        chk.append(dict(config=n, Q_L40=total(q40), err_L40=err_total(q40), Q_L160=total(q160),
                        err_L160=err_total(q160), ratio=ratio(q40, q160)[0], ratio_err=ratio(q40, q160)[1]))
    if chk:
        pd.DataFrame(chk).to_csv(RES / f'check_L40_vs_L160{SUF}.csv', index=False, float_format='%.4g')

    pred = pd.DataFrame(ROWS)
    pred.to_csv(RES / f'predictions{SUF}.csv', index=False, float_format='%.4g')
    S['n_configs_available'] = len(have)
    json.dump(S, open(RES / f'summary{SUF}.json', 'w'), indent=1)
    figures(gapdf, gasdf, distdf, absdf)
    print(pred[['block', 'label', 'ratio', 'err']].to_string())


def figures(gapdf, gasdf, distdf, absdf):
    plt.rcParams.update({'font.size': 10.5})
    # gap
    if len(gapdf):
        fig, ax = plt.subplots(figsize=(6.4, 4.3))
        cols = plt.cm.tab10.colors
        for i, (s, sub) in enumerate(gapdf[gapdf['time'] == 'all'].groupby('series')):
            dc = sub[sub['method'] == 'depth cut']
            ax.errorbar(np.r_[dc['gap'], 30], np.r_[dc['ratio'], 1], yerr=np.r_[dc['err'], 0], fmt='-',
                        color=cols[i], lw=1.2, label=f'{s} (depth cut)')
            dr = sub[sub['method'] == 'drop-in']
            if len(dr):
                ax.errorbar(dr['gap'], dr['ratio'], yerr=dr['err'], fmt='o', color=cols[i], ms=5,
                            label=f'{s} (drop-in cathode)')
        g = np.linspace(0, 30, 2)
        ax.plot(g, g / 30, ':', color='0.5', label='proportional to the gap')
        ax.set_xlabel('active drift gap [mm] (readout plane fixed)')
        ax.set_ylabel('flash charge / charge with 30 mm')
        ax.set_xlim(0, 31)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7.5, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f'gap_scan{SUF}.png', dpi=150)
        plt.close(fig)
    # gas
    if len(gasdf):
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        gases = list(dict.fromkeys(gasdf['gas']))
        x = np.arange(len(gases))
        for j, (tgt, c) in enumerate((('capsule', '#3b6ea8'), ('none', '#c77d2e'))):
            sub = gasdf[gasdf['target'] == tgt].set_index('gas').reindex(gases)
            ax.bar(x + (j - 0.5) * 0.38, sub['ratio'], 0.36, yerr=sub['err'], color=c, alpha=0.85,
                   label=f'flash primaries, {tgt}')
            if 'flash_over_mip_rel_ArIso' in sub:
                ax.plot(x + (j - 0.5) * 0.38, sub['flash_over_mip_rel_ArIso'], 'k_', ms=14, mew=2,
                        label='flash / MIP primaries' if j == 0 else None)
        ax.axhline(1, color='0.6', lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([g.replace('ArIso9010', 'Ar/iso 90/10') for g in gases], rotation=20, fontsize=9)
        ax.set_ylabel('relative to Ar/iC4H10 90/10')
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f'gas{SUF}.png', dpi=150)
        plt.close(fig)
    # distance
    if len(distdf):
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for i, (s, sub) in enumerate(distdf.groupby('series', sort=False)):
            ax.errorbar(sub['dist_cm'], sub['ratio'], yerr=sub['err'], fmt='o-', color=plt.cm.tab10.colors[i],
                        label=s)
            if s.startswith(('capsule', 'no target, Ar/iso')):
                ax.plot(sub['dist_cm'], sub['Q_field'] / sub[sub['dist_cm'] == 20.45]['Q'].values[0], '--',
                        color=plt.cm.tab10.colors[i], lw=1, label=f'{s}: hall-field part')
        ax.set_yscale('log')
        ax.set_xlabel('distance of the chamber window from the beam axis [cm]')
        ax.set_ylabel('flash charge / charge at 20 cm')
        ax.legend(fontsize=7.5, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / f'distance{SUF}.png', dpi=150)
        plt.close(fig)
    # depth profile (charge per mm vs distance from mesh) for the reference and no target
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for n, c in (('J_ref', '#3b6ea8'), ('J_none', '#c77d2e'), ('F_He_empty_30', '#5a9a5a')):
        if not available(n):
            continue
        r = load(n)
        tot = [q_drift(n, gap=DZ_EDGES[k + 1], dmin=DZ_EDGES[k]).sum() for k in range(len(DZ_EDGES) - 1)]
        w = np.diff(DZ_EDGES)
        dens = np.array(tot) / w
        ax.stairs(dens / dens[3:].mean(), DZ_EDGES, color=c, label=CONFIGS[n][4])
    ax.set_xlabel('distance from the mesh [mm]')
    ax.set_ylabel('charge per mm / mean beyond 2 mm')
    ax.set_ylim(0, None)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / f'depth_profile{SUF}.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    if '--rescaled' in sys.argv:
        WB, WF, SUF = SCALE, 2.0, '_rescaled'
    main()
