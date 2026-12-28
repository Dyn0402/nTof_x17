"""Tables and figures for analyze.py (see its docstring)."""
from __future__ import annotations

import json
import sys

import numpy as np

import analyze as A

MEAS = dict(total=3.38e7 * 8.5 / 7, e10_100=1.66e6 * 8.5 / 7, e100_200=4.6e5 * 8.5 / 7)   # in beam per 8.5e12 (Pavon-Rodriguez 2025; total = sum of the published flux file, was 2.2e7 until 2026-12-28)
OPT_BANDS_EV = [(1e3, 1e5), (1e5, 1e6), (1e6, 1e7), (1e7, 1e8), (1e8, 2e8), (2e8, 1e11)]
R_BEAM = 4.5     # cm, radius of the in-beam disk (as the optical transport)


def div(a, b):
    return a / b if b else float('nan')


def plt_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10.5, 'figure.figsize': (6.4, 4.3), 'axes.grid': True, 'grid.alpha': 0.3,
                         'savefig.dpi': 130, 'savefig.bbox': 'tight', 'lines.linewidth': 1.6,
                         'axes.prop_cycle': matplotlib.cycler(color=['#257de0', '#f47230', '#00b894', '#f2a600',
                                                                     '#ee7fac', '#008a17', '#7a7a7a'])})
    return plt


def plane(R, k):
    d = R['d']
    return (d['kind'] == 1) & (d['id'] == k)


# ----------------------------------------------------------------------------- 1. validation
def validation(data, ref, out):
    plt = plt_setup()
    opt = json.load(open(A.OPTICAL / 'fluka_dump_summary.json'))
    ol = np.load(A.WORK / 'source_terms/inbeam_neutron_list.npz')
    res = {}
    for tag, R in data.items():
        d = R['d']
        m = plane(R, 1) & (R['r'] < R_BEAM) & (R['species'] == 'neutron') & (d['uz'] > 0)
        Eev = d['E'].astype(np.float64) * 1e6
        rows = []
        for lo, hi in OPT_BANDS_EV:
            v, e = A.tally(R, m & (Eev >= lo) & (Eev < hi), 1.0)
            oo = float(ol['w'][(ol['E_eV'] >= lo) & (ol['E_eV'] < hi)].sum())
            rows.append(dict(band_eV=f'{lo:g}-{hi:g}', g4=v, g4_err=e, optical=oo, ratio=v / oo if oo else np.nan))
        v1, e1 = A.tally(R, m & (Eev >= 1e3), 1.0)
        o1 = float(ol['w'][ol['E_eV'] >= 1e3].sum())
        o_low = float(ol['w'][ol['E_eV'] < 1e3].sum())
        # uncollided only (gen 0, no interaction)
        vu, eu = A.tally(R, m & (Eev >= 1e3) & (d['gen'] == 0) & (d['fvol'] < 0), 1.0)
        tot_equiv = v1 + o_low * div(v1, o1)
        res[tag] = dict(bands=rows, g4_above_1keV=v1, g4_above_1keV_err=e1, g4_uncollided_above_1keV=vu,
                        optical_above_1keV=o1, optical_below_1keV=o_low, g4_equiv_total=tot_equiv,
                        scale_total=div(MEAS['total'], tot_equiv))
        v10, e10 = A.tally(R, m & (Eev >= 1e7) & (Eev < 1e8), 1.0)
        v100, e100 = A.tally(R, m & (Eev >= 1e8) & (Eev < 2e8), 1.0)
        res[tag].update(scale_10_100MeV=div(MEAS['e10_100'], v10), scale_100_200MeV=div(MEAS['e100_200'], v100),
                        g4_10_100MeV=v10, g4_100_200MeV=v100)
        # profile: r50, r90 of in-beam neutrons above 1 keV
        mm = m & (Eev >= 1e3)
        r, w = R['r'][mm], R['W'][mm]
        if len(r):
            o = np.argsort(r)
            c = np.cumsum(w[o]) / w.sum()
            res[tag]['r50_mm'] = float(10 * r[o][min(np.searchsorted(c, 0.5), len(c) - 1)])
            res[tag]['r90_mm'] = float(10 * r[o][min(np.searchsorted(c, 0.9), len(c) - 1)])
        # in-beam photons
        mg = plane(R, 1) & (R['r'] < R_BEAM) & (R['species'] == 'photon') & (d['uz'] > 0)
        prow = {}
        for (lo, hi), lab in zip(A.TBANDS, A.TB_LAB):
            v, e = A.tally(R, mg & A.tband(R, lo, hi), 1.0)
            key = f't_{lo:g}_{hi:g}_ns'
            prow[lab] = dict(g4=v, err=e, optical=opt['photon'].get(key, {}).get('n', np.nan))
        res[tag]['inbeam_photons'] = prow
    # optical profile for comparison (subsample of the dump, neutrons above 1 keV)
    try:
        sys.path.insert(0, str(A.HERE.parents[1]))
        from ear2_beam.optical_transport import transport, COLLIMATION, DT
        import glob
        fs = sorted(glob.glob(str(A.WORK / 'fluka/ph4/*EAR2.bin')))[:80]
        dd = np.concatenate([np.fromfile(f, DT) for f in fs])
        dd = dd[(dd['ij'] == 8) & (dd['E'] * 1e9 >= 1e3)]
        Ro = transport(dd, COLLIMATION['july2021'], 19.5, 100, np.random.default_rng(3))
        r = np.hypot(Ro[:, 0], Ro[:, 1])
        o = np.argsort(r)
        c = np.cumsum(Ro[o, 4]) / Ro[:, 4].sum()
        res['optical_profile_above_1keV'] = dict(r50_mm=float(10 * r[o][np.searchsorted(c, 0.5)]),
                                                 r90_mm=float(10 * r[o][np.searchsorted(c, 0.9)]))
    except Exception as ex:  # noqa: BLE001
        res['optical_profile_above_1keV'] = str(ex)

    # spectrum figure (reference tag)
    R = data[ref]
    d = R['d']
    m = plane(R, 1) & (R['r'] < R_BEAM) & (R['species'] == 'neutron') & (d['uz'] > 0)
    edges = np.logspace(3, 10.5, 46)
    h, _ = np.histogram(d['E'][m] * 1e6, edges, weights=R['W'][m])
    ho, _ = np.histogram(ol['E_eV'], edges, weights=ol['w'])
    lw = np.log(edges[1:] / edges[:-1])
    fig, ax = plt.subplots()
    ax.step(edges[:-1], ho / lw, where='post', label='optical transport (straight rays)', color='0.4')
    ax.step(edges[:-1], h / lw, where='post', label='Geant4 (this model), r < 4.5 cm', color='C0')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('neutron energy [eV]'); ax.set_ylabel('dN/dlnE per pulse (8.5e12 p)')
    ax.set_title('In-beam neutrons at 19.5 m')
    ax.legend()
    fig.savefig(A.FIG / 'inbeam_neutron_spectrum.png'); plt.close(fig)

    # out-of-beam neutron fluence vs radius, per 7e12 protons (Weiss 2015 Fig. 11)
    redges = np.array([0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 125, 150])
    area = np.pi * (redges[1:] ** 2 - redges[:-1] ** 2)
    prof = {}
    fig, ax = plt.subplots()
    for tag, R in data.items():
        d = R['d']
        tg = d['t'].astype(np.float64)
        for lab, (lo, hi), ls in (('TOF < 1 us', (0, 1000), '-'), ('TOF 1-10 us', (1000, 10000), '--')):
            m = plane(R, 1) & (R['species'] == 'neutron') & (tg >= lo) & (tg < hi)
            vals, errs = [], []
            for i in range(len(area)):
                mm = m & (R['r'] >= redges[i]) & (R['r'] < redges[i + 1])
                v, e = A.tally(R, mm, d['L'].astype(np.float64) / area[i] * 7 / 8.5)
                vals.append(v); errs.append(e)
            prof[f'{tag} {lab}'] = dict(r_edges=redges.tolist(), fluence_per_cm2_per_7e12=vals, err=errs)
            if tag in ('ntof_shielding', ref):
                rc = 0.5 * (redges[1:] + redges[:-1])
                ax.errorbar(rc, vals, yerr=errs, ls=ls, marker='.', label=f'{tag}: {lab}')
    ax.plot([24], [80], 'k*', ms=12, label='Weiss 2015: < 1 us, r = 24 cm')
    ax.plot([24, 24], [15, 20], 'k-', lw=4, label='Weiss 2015: 1-10 us')
    ax.set_yscale('log'); ax.set_xlabel('radius from the beam axis [cm]')
    ax.set_ylabel('neutron fluence [cm$^{-2}$ per 7e12 p]'); ax.set_title('Neutron fluence at 19.5 m (neutrons > 1 keV)')
    ax.legend(fontsize=8)
    fig.savefig(A.FIG / 'outofbeam_neutron_fluence_vs_r.png'); plt.close(fig)
    res['outofbeam_profile'] = prof
    json.dump(res, open(out / 'validation.json', 'w'), indent=1, default=float)
    return res


# ----------------------------------------------------------------------------- 2. field at the chambers
def field(data, ref, out):
    plt = plt_setup()
    res = {}
    for tag, R in data.items():
        base = A.chamber_mask(R)
        rows = A.field_table(R, base)
        A.write_csv(out / f'chamber_field_{tag}.csv', rows)
        res[tag] = rows
    R = data[ref]
    d = R['d']
    base = A.chamber_mask(R)
    L = d['L'].astype(np.float64)
    # time distribution
    edges = np.logspace(0, 5, 51)
    fig, ax = plt.subplots()
    for nm, gm in (('photons', R['species'] == 'photon'), ('neutrons > 50 keV', (R['species'] == 'neutron') & (d['E'] > 0.05)),
                   ('protons', R['species'] == 'proton'), ('e+-', np.isin(d['pdg'], [11, -11])),
                   ('pi, mu', np.isin(d['pdg'], [211, -211, 13, -13]))):
        m = base & gm
        h, _ = np.histogram(np.clip(R['trel'][m], 1.0, None), edges, weights=(R['W'] * L / A.V_CH_CELLS)[m])
        ax.step(edges[:-1], h / np.log(edges[1:] / edges[:-1]), where='post', label=nm)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('time after the first in-beam photon [ns]'); ax.set_ylabel('dΦ/dln t [cm$^{-2}$ per pulse]')
    ax.set_ylim(1e-3, None)
    ax.set_title('Field at the chambers (r 20-45 cm, 19.3-19.7 m)'); ax.legend(fontsize=8)
    fig.savefig(A.FIG / 'chamber_field_time.png'); plt.close(fig)
    # energy spectra (prompt, < 1 us)
    edges = np.logspace(-3, 4, 57)
    fig, ax = plt.subplots()
    pr = base & (R['trel'] < 1000)
    for nm, gm in (('photons', R['species'] == 'photon'), ('neutrons', R['species'] == 'neutron'), ('protons', R['species'] == 'proton'),
                   ('e+-', np.isin(d['pdg'], [11, -11])), ('pi+-', np.isin(d['pdg'], [211, -211])), ('mu', np.isin(d['pdg'], [13, -13]))):
        m = pr & gm
        h, _ = np.histogram(d['E'][m], edges, weights=(R['W'] * L / A.V_CH_CELLS)[m])
        ax.step(edges[:-1], h / np.log(edges[1:] / edges[:-1]), where='post', label=nm)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('kinetic energy [MeV]'); ax.set_ylabel('dΦ/dlnE [cm$^{-2}$ per pulse]')
    ax.set_ylim(1e-4, None)
    ax.set_title('Prompt field at the chambers (< 1 us)'); ax.legend(fontsize=8)
    fig.savefig(A.FIG / 'chamber_field_spectra.png'); plt.close(fig)

    # directions and creation heights
    dirs = {}
    for g in A.GROUPS:
        gm = base & A.group_mask(R, g) & (R['trel'] < 1000)
        tot, _ = A.tally(R, gm, L)
        if tot <= 0:
            continue
        up, _ = A.tally(R, gm & (d['uz'] > 0.5), L)
        dn, _ = A.tally(R, gm & (d['uz'] < -0.5), L)
        below, _ = A.tally(R, gm & (d['vz'] < 1846.3), L)
        above, _ = A.tally(R, gm & (d['vz'] > 2010), L)
        dirs[g[0]] = dict(up_frac=up / tot, down_frac=dn / tot, side_frac=1 - (up + dn) / tot,
                          created_below_floor_top=below / tot, created_above_station=above / tot)
    res['directions_prompt'] = dirs
    json.dump(res, open(out / 'chamber_field.json', 'w'), indent=1, default=float)
    return res


# ----------------------------------------------------------------------------- 3. radius and height
def geometry_dependence(data, ref, out):
    plt = plt_setup()
    R = data[ref]
    d = R['d']
    redges = np.array([0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 125, 150])
    area = np.pi * (redges[1:] ** 2 - redges[:-1] ** 2)
    groups = (('photons', R['species'] == 'photon'), ('neutrons > 50 keV', (R['species'] == 'neutron') & (d['E'] > 0.05)),
              ('charged hadrons + mu', np.isin(d['pdg'], [2212, 211, -211, 13, -13, 1000010020, 1000020040])),
              ('e+-', np.isin(d['pdg'], [11, -11])))
    res = dict(r_edges=redges.tolist())
    fig, ax = plt.subplots()
    for nm, gm in groups:
        for k, zlab in ((0, '19.0 m'), (1, '19.5 m'), (2, '20.0 m')):
            m = plane(R, k) & gm & (R['trel'] < 1000)
            vals, errs = [], []
            for i in range(len(area)):
                v, e = A.tally(R, m & (R['r'] >= redges[i]) & (R['r'] < redges[i + 1]), d['L'].astype(np.float64) / area[i])
                vals.append(v); errs.append(e)
            res[f'{nm} @ {zlab}'] = dict(fluence=vals, err=errs)
            if k == 1:
                ax.errorbar(0.5 * (redges[1:] + redges[:-1]), vals, yerr=errs, marker='.', label=nm)
    ax.axvspan(20, 45, color='0.85', zorder=0, label='chambers')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('radius [cm]')
    ax.set_ylabel('fluence < 1 us [cm$^{-2}$ per pulse]'); ax.set_title('Prompt fluence vs radius at 19.5 m')
    ax.legend(fontsize=8)
    fig.savefig(A.FIG / 'prompt_fluence_vs_radius.png'); plt.close(fig)
    # cells: radius x height (track length), prompt
    cells = {}
    L = d['L'].astype(np.float64)
    for nm, gm in groups:
        grid = np.zeros((6, 10)); egrid = np.zeros((6, 10))
        for iz in range(6):
            for ir in range(10):
                vol = np.pi * (A.CELL_R[ir + 1] ** 2 - A.CELL_R[ir] ** 2) * 20.0
                m = (d['kind'] == 2) & (d['id'] == iz * 10 + ir) & gm & (R['trel'] < 1000)
                grid[iz, ir], egrid[iz, ir] = A.tally(R, m, L / vol)
        cells[nm] = dict(fluence=grid.tolist(), err=egrid.tolist())
    res['cells_prompt'] = dict(r_edges=A.CELL_R, z_edges=A.CELL_Z, groups=cells)
    json.dump(res, open(out / 'fluence_vs_radius_height.json', 'w'), indent=1, default=float)
    return res


# ----------------------------------------------------------------------------- 4. origins
SRC_BANDS = [('source photons', None), ('source n < 1 MeV', (0, 1)), ('source n 1-20 MeV', (1, 20)),
             ('source n 20-100 MeV', (20, 100)), ('source n > 100 MeV', (100, 1e9))]


def src_mask(R, b):
    d = R['d']
    if b[1] is None:
        return d['src'] == 1
    return (d['src'] == 0) & (d['srcE'] >= b[1][0]) & (d['srcE'] < b[1][1])


def origins(data, ref, out, elec):
    R = data[ref]
    d = R['d']
    base = A.chamber_mask(R)
    L = d['L'].astype(np.float64) / A.V_CH_CELLS
    sp_groups = (('photons', R['species'] == 'photon'), ('neutrons > 50 keV', (R['species'] == 'neutron') & (d['E'] > 0.05)),
                 ('charged', np.isin(d['pdg'], [2212, 211, -211, 13, -13, 11, -11]) | (d['pdg'] > 1000000000)))
    res = {}
    for key, cl in (('first_interaction_of_source_particle', R['fclass']), ('creation_volume', R['vclass'])):
        tab = {}
        for vc in sorted(set(cl[base])):
            row = {}
            for (lo, hi), lab in zip(A.TBANDS[:4], A.TB_LAB[:4]):
                for gn, gm in sp_groups:
                    v, e = A.tally(R, base & gm & (cl == vc) & A.tband(R, lo, hi), L)
                    row[f'{gn} {lab}'] = (v, e)
                v, e = A.tally(R, base & (cl == vc) & A.tband(R, lo, hi), elec)
                row[f'electrons {lab}'] = (v, e)
            v, e = A.tally(R, base & (cl == vc) & (R['trel'] < 1000), elec)
            row['electrons 0-1000 ns'] = (v, e)
            tab[vc] = row
        res[key] = tab
    tab = {}
    for b in SRC_BANDS:
        row = {}
        sm = src_mask(R, b)
        for (lo, hi), lab in zip(A.TBANDS, A.TB_LAB):
            for gn, gm in sp_groups:
                row[f'{gn} {lab}'] = A.tally(R, base & gm & sm & A.tband(R, lo, hi), L)
            row[f'electrons {lab}'] = A.tally(R, base & sm & A.tband(R, lo, hi), elec)
        row['electrons 0-1000 ns'] = A.tally(R, base & sm & (R['trel'] < 1000), elec)
        tab[b[0]] = row
    res['source_particle'] = tab
    # disk-radius independence
    tab = {}
    for lo, hi in ((0, 3.5), (3.5, 8), (8, 12), (12, 16)):
        sm = (d['rdisk'] >= lo) & (d['rdisk'] < hi)
        tab[f'r_disk {lo}-{hi} cm'] = dict(
            electrons_prompt=A.tally(R, base & sm & (R['trel'] < 1000), elec),
            neutron_fluence_prompt=A.tally(R, base & sm & (R['species'] == 'neutron') & (R['trel'] < 1000), L),
            photon_fluence_prompt=A.tally(R, base & sm & (R['species'] == 'photon') & (R['trel'] < 1000), L))
    res['disk_radius'] = tab
    json.dump(res, open(out / 'origins.json', 'w'), indent=1, default=float)
    return res


# ----------------------------------------------------------------------------- 5/6. electrons and lead
def electrons_and_lead(data, ref, out):
    res = {}
    elec_ref = None
    for tag, R in data.items():
        base = A.chamber_mask(R)
        res[tag] = {}
        for k in (1e-3, 3e-3):
            rows, el = A.ionisation(R, base, k_gamma=k)
            res[tag][f'k={k:g}'] = rows
            if tag == ref and k == 2e-3:
                elec_ref = el
        rows, el = A.ionisation(R, base, k_gamma=2e-3)
        res[tag]['k=0.002'] = rows
        if tag == ref:
            elec_ref = el
            A.write_csv(out / f'electrons_per_chamber_{tag}.csv', rows)
    json.dump(res, open(out / 'electrons_per_chamber.json', 'w'), indent=1, default=float)
    # lead filter
    R = data[ref]
    d = R['d']
    base = A.chamber_mask(R)
    T_tot, T_rem = A.lead_factor(R)
    L = d['L'].astype(np.float64) / A.V_CH_CELLS
    lead = {}
    for (lo, hi), lab in list(zip(A.TBANDS, A.TB_LAB)) + [((0, 1000), '0-1000 ns')]:
        tb = base & A.tband(R, lo, hi)
        row = {}
        for nm, gm, val in (('electrons', np.ones(len(d), bool), elec_ref), ('photon fluence', R['species'] == 'photon', L),
                            ('neutron fluence >50 keV', (R['species'] == 'neutron') & (d['E'] > 0.05), L),
                            ('charged fluence', np.isin(d['pdg'], [2212, 211, -211, 13, -13, 11, -11]), L)):
            v0, _ = A.tally(R, tb & gm, val)
            v1, _ = A.tally(R, tb & gm, val * T_tot)
            v2, _ = A.tally(R, tb & gm, val * T_rem)
            row[nm] = dict(no_lead=v0, lead_total_xs=v1, lead_nonelastic_xs=v2,
                           factor_total=v1 / v0 if v0 else np.nan, factor_nonelastic=v2 / v0 if v0 else np.nan)
        lead[lab] = row
    # in-beam at 19.5: photons and neutrons
    m = plane(R, 1) & (R['r'] < R_BEAM) & (d['uz'] > 0)
    for nm, gm in (('in-beam photons', R['species'] == 'photon'), ('in-beam neutrons', R['species'] == 'neutron')):
        v0, _ = A.tally(R, m & gm, 1.0)
        v1, _ = A.tally(R, m & gm, T_tot)
        v2, _ = A.tally(R, m & gm, T_rem)
        lead[nm] = dict(no_lead=v0, factor_total=div(v1, v0), factor_nonelastic=div(v2, v0))
    json.dump(lead, open(out / 'lead_filter.json', 'w'), indent=1, default=float)
    return res, elec_ref, lead


# ----------------------------------------------------------------------------- 7. phase space
def phase_space(data, ref):
    R = data[ref]
    d = R['d']
    m = d['kind'] == 0
    vc = np.array(sorted(set(R['vclass'][m])))
    fc = np.array(sorted(set(R['fclass'][m])))
    dt = np.dtype([('pdg', '<i4'), ('E_MeV', '<f4'), ('x_cm', '<f4'), ('y_cm', '<f4'), ('h_cm', '<f4'), ('ux', '<f4'),
                   ('uy', '<f4'), ('uz', '<f4'), ('t_ns', '<f4'), ('t_rel_ns', '<f4'), ('w_per_pulse', '<f8'),
                   ('creation_class', '<i2'), ('first_int_class', '<i2'), ('creator_process', '<i2'), ('src_type', '<i2'),
                   ('src_E_MeV', '<f4'), ('r_disk_cm', '<f4'), ('event', '<i4'), ('vtx_h_cm', '<f4')])
    o = np.zeros(int(m.sum()), dt)
    o['pdg'], o['E_MeV'] = d['pdg'][m], d['E'][m]
    o['x_cm'], o['y_cm'], o['h_cm'] = d['x'][m], d['y'][m], d['z'][m]
    o['ux'], o['uy'], o['uz'] = d['ux'][m], d['uy'][m], d['uz'][m]
    o['t_ns'], o['t_rel_ns'], o['w_per_pulse'] = d['t'][m], R['trel'][m], R['W'][m]
    o['creation_class'] = np.searchsorted(vc, R['vclass'][m].astype(str))
    o['first_int_class'] = np.searchsorted(fc, R['fclass'][m].astype(str))
    o['creator_process'] = d['cproc'][m]
    o['src_type'], o['src_E_MeV'], o['r_disk_cm'] = d['src'][m], d['srcE'][m], d['rdisk'][m]
    o['event'], o['vtx_h_cm'] = d['evt'][m], d['vz'][m]
    p = A.FIG / f'station_phase_space_{ref}.npy'
    np.save(p, o)
    meta = dict(file=str(p), n=len(o), creation_classes=vc.tolist(), first_int_classes=fc.tolist(), processes=R['procs'],
                frame='x, y horizontal (beam axis at 0), h = height above the target centre (cm); station = cylinder '
                      'r < 70 cm, 1890 < h < 2010 cm, with the pipe pieces inside r < 10 cm as in the geometry config',
                weights='per pulse of 8.5e12 protons, FLUKA dump normalisation (multiply by the in-beam scale factor '
                        'to match the measured beam)',
                note='every entry into the cylinder from outside; a particle that leaves and re-enters appears twice')
    json.dump(meta, open(A.FIG / f'station_phase_space_{ref}.json', 'w'), indent=1)
    return meta


def run(data, ref):
    out = A.RES
    v = validation(data, ref, out)
    print('validation done', flush=True)
    f = field(data, ref, out)
    print('field done', flush=True)
    g = geometry_dependence(data, ref, out)
    print('geometry done', flush=True)
    e, elec, lead = electrons_and_lead(data, ref, out)
    print('electrons done', flush=True)
    o = origins(data, ref, out, elec)
    print('origins done', flush=True)
    ps = phase_space(data, ref)
    print('phase space', ps['n'], flush=True)
    summary = dict(events={t: R['nev'] for t, R in data.items()})
    json.dump(summary, open(out / 'run_summary.json', 'w'), indent=1)
