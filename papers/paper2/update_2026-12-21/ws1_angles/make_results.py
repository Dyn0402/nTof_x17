#!/usr/bin/env python3
"""make_results.py -- collect every number of WS1 that the Paper II text will cite into results.json (value, uncertainty,
source script, input path, the Paper II location it feeds). Reads only the result jsons of this folder and the two
generated results of papers/paper2 (hits_daq/results/tiers_map1_det3.json, figs/inputs/toy_floor_measured.json).

    .venv/bin/python papers/paper2/update_2026-12-21/ws1_angles/make_results.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
R = os.path.join(HERE, 'results')
W = os.path.relpath(HERE, REPO)


def J(p):
    return json.load(open(p))


def rng(vals, nd=2):
    return [round(min(vals), nd), round(max(vals), nd)]


def main():
    cf = J(os.path.join(R, 'confirm_fleet.json'))
    fl = J(os.path.join(R, 'fleet_map1.json'))
    ev = J(os.path.join(R, 'event_display_map1.json'))
    s7 = J(os.path.join(R, 'sec7_map.json'))
    tm = J(os.path.join(REPO, 'papers', 'paper2', 'hits_daq', 'results', 'tiers_map1_det3.json'))
    tf = J(os.path.join(REPO, 'papers', 'paper2', 'figs', 'inputs', 'toy_floor_measured.json'))
    out = dict(date='2026-12-21', workstream='WS1, bench angles on both footings (PLAN_2026-12-21.md)',
               footings=dict(map='per-mounting map of the drift direction (map1, 2026-11-24), cross-validated in five time '
                                 'blocks: Paper I v5 angle', bow='pass-1 angle with the quadratic bow correction alone '
                                                                   '(Paper II draft of 11-18)',
                             no_map='tan = (1e3 w - w0)/(kw v): no bow and no map (tiers table, event display)'),
               numbers={})
    N = out['numbers']

    # ---- step 1: fleet table
    src1 = dict(script=f'{W}/confirm_fleet.py', input='papers/paper1_v2/figs/out/angle_resolution_v2.json; per_event.npz '
                '($WORK_DATA/claude-jobs/twotrack, d006ab29/p1res) joined to map1 ($WORK_DATA/claude-jobs/d006ab29/map1)',
                paper2='sections/09_fleet_outlook.tex:15-27 (tab:fleet), :4-6; main.tex:36; 10_conclusions.tex:6-8; '
                       '05_physics_floor.tex:12')
    for ch, e in cf['chambers'].items():
        for v in 'xy':
            d = e[v]
            N[f'fleet_{ch}_{v}_map'] = dict(value=round(d['map'], 2), unc=round(d['map_err'], 3), unit='deg', n=d['n'],
                                            row=d['row'], **src1)
            N[f'fleet_{ch}_{v}_bow_same_tracks'] = dict(value=round(d['bow_same'], 2), unc=round(d['bow_same_err'], 3),
                                                        unit='deg', n=d['n'], **src1)
            if 'bow_all' in d and ch in ('D', 'E'):
                N[f'fleet_{ch}_{v}_bow_all_tracks'] = dict(value=round(d['bow_all'], 2), unc=round(d['bow_all_err'], 3),
                                                           unit='deg', n=d['n_all'],
                                                           note='railed tracks included: the footing of the 11-18 tab:fleet',
                                                           **src1)
                N[f'fleet_{ch}_{v}_frac_railed_left_out'] = dict(value=round(d['frac_railed_left_out'], 3), unc=None,
                                                                 unit='fraction', **src1)
    N['fleet_paper1_agrees'] = dict(value=cf['all_agree'], unc=None, unit='bool', **src1)
    N['ratio_A_map_to_floor'] = dict(value=[round(0.7593 / 0.35, 1), round(0.6925 / 0.35, 1)], unc=None, unit='',
                                     note='A map s68 X, Y over the 0.34-0.36 deg simulated floor (05_physics_floor.tex:6); '
                                          'WS2 owns the floor and the remainder',
                                     script=src1['script'], input=src1['input'],
                                     paper2='main.tex:40; 05_physics_floor.tex:12-13; 10_conclusions.tex:15')

    # ---- step 2: fleet figure
    src2 = dict(script=f'{W}/fleet_map1.py', input='$WORK_DATA/paper2_update/ws1/{hits,rays,frames} (fetch_inputs.py, EOS '
                'Analysis_rr1, paper1_eff/budget, paper1_floor/frames) + map1 tables',
                paper2='sections/09_fleet_outlook.tex:31-37, fig:fleet (figures/fleet.pdf)')
    ex = fl['excl_railed']
    names = {'det3': 'A', 'det2': 'B', 'det6': 'C', 'det7': 'D', 'det4': 'E'}
    H0 = [ex[d]['views'][v]['H0']['s68'] for d in ex for v in 'xy']
    Wm = [ex[d]['views'][v]['W']['d_map']['s68'] for d in ex for v in 'xy']
    Wold = [ex[d]['views'][v]['W']['d_vt']['s68'] for d in ex for v in 'xy']
    pH = [ex[d]['views'][v]['pos_core_um']['H0'] for d in ex for v in 'xy']
    pW = [ex[d]['views'][v]['pos_core_um']['W'] for d in ex for v in 'xy']
    N['fleetfig_H0_range'] = dict(value=rng(H0), unc=None, unit='deg', **src2)
    N['fleetfig_H0_range_AB'] = dict(value=rng([ex[d]['views'][v]['H0']['s68'] for d in ('det3', 'det2') for v in 'xy']),
                                     unc=None, unit='deg', **{**src2, 'paper2': 'main.tex:37 (hit line on the uniform chambers)'})
    N['fleetfig_W_map_range'] = dict(value=rng(Wm), unc=None, unit='deg', note='FD convention (slope + 40 mm tilt removed, '
                                     '|d|<=5), calibration rows', **src2)
    N['fleetfig_W_vt_same_events_range'] = dict(value=rng(Wold), unc=None, unit='deg', note='the 10-31 arm on the same '
                                                'events (railed D/E out)', **src2)
    N['fleetfig_pos_H0_um'] = dict(value=rng(pH, 0), unc=None, unit='um', **src2)
    N['fleetfig_pos_W_um'] = dict(value=rng(pW, 0), unc=None, unit='um', **src2)
    for d in ex:
        c = names[d]
        e = ex[d]['eff_5mm']
        N[f'fleetfig_{c}_eff_W_minus_H0_points'] = dict(value=round(100 * (e['W'] - e['H0']), 1), unc=None, unit='points',
                                                        W=round(100 * e['W'], 1), H0=round(100 * e['H0'], 1), **src2)
        for v in 'xy':
            w = ex[d]['views'][v]['W']['d_map']
            N[f'fleetfig_{c}_{v}'] = dict(value=dict(H0=round(ex[d]['views'][v]['H0']['s68'], 2), W_map=round(w['s68'], 2),
                                                     W_map_plain_noclip=round(w['s68_plain_noclip'], 2)),
                                          unc=dict(H0=round(ex[d]['views'][v]['H0']['s68_err'], 3),
                                                   W_map=round(w['s68_err'], 3)), unit='deg',
                                          n=ex[d]['views'][v]['n_common'], **src2)

    # ---- step 3: tiers table
    src3 = dict(script='papers/paper2/hits_daq/tiers_map1.py -> make_tiers_table.py',
                input='$WORK_DATA/paper2_hits/eos_tables/tiers_*_det3, $WORK_DATA/paper2_update/ws1/h2c/, map1 tables',
                paper2='tables/tiers.tex (new block), sections/06_hits_vs_waveforms.tex:13-17, caption :46-56')
    for run, lab in (('sat', 'run1'), ('p2', 'run2')):
        for v in 'xy':
            t = tm[run][v]
            for k in ('W', 'W_map', 'W_bow_block', 'H0', 'H0_plus_map_corr', 'H2c', 'H2c_plus_map_corr'):
                s = t[k]
                N[f'tiers_A_{lab}_{v}_{k}'] = dict(value=dict(s68=round(s['s68'], 2), in5=round(100 * s['frac_in5'], 0),
                                                              steep=round(s['steep'], 2)), unc=None, unit='deg / % / deg',
                                                   n=s['n'], indicative=k.endswith('map_corr'), **src3)

    # ---- step 4: event display
    src4 = dict(script=f'{W}/event_display_map1.py', input='papers/paper2/figs/out/event_waveforms.json; map1 sat_det3 table',
                paper2='sections/03_hits_fail.tex:10-14, caption :26-28')
    for v in 'xy':
        a = ev['angles_deg'][v]
        N[f'event6693_{v}'] = dict(value={k: round(a[k], 2) for k in ('reference', 'hits', 'fit_no_map_figure',
                                                                      'fit_bow_block', 'fit_map_prod', 'fit_map_cv')},
                                   unc=None, unit='deg', **src4)
    N['event_rule_on_map_footing'] = dict(value=ev['selection']['picks'], unc=None, unit='',
                                          note='the rule of make_event_waveforms.py with d = tan_map(cv) - tan_ref', **src4)

    # ---- step 5: toy_floor pin
    src5 = dict(script='papers/paper2/figs/make_toy_floor.py (--refresh)', input='papers/paper2/figs/inputs/'
                'toy_floor_measured.json', paper2='sections/05_physics_floor.tex:37-44 (fig:toy_floor)')
    for f, e in tf['footings'].items():
        N[f'toy_floor_measured_{f}'] = dict(value={v: rng(e['views'][v]['s68']) for v in 'xy'}, unc=None, unit='deg',
                                            source=e['source'], sha256=e['sha256'], **src5)

    # ---- step 6: §7
    src6 = dict(script=f'{W}/sec7_map.py', input='papers/paper1_v2/figs/out/angle_resolution_v2{,_pass1}.json; '
                'per_event.npz of the drift- and gain-scan rows ($WORK_DATA/claude-jobs/d006ab29/p1res) + map1 tables')
    ang = s7['angle']
    for f in ('map', 'bow'):
        for ch in ('A', 'B'):
            N[f'angle_dep_{ch}_{f}_within16'] = dict(value={v: rng(ang[f][f'{ch}_{v}']['inner_16']) for v in 'xy'},
                                                     unc=None, unit='deg', paper2='sections/09_fleet_outlook.tex:7-8',
                                                     **src6)
            N[f'angle_dep_{ch}_{f}_outer4'] = dict(value={v: ang[f][f'{ch}_{v}']['outer_4'] and rng(ang[f][f'{ch}_{v}']['outer_4'])
                                                          for v in 'xy'},
                                                   n={v: ang[f][f'{ch}_{v}']['outer_n'] for v in 'xy'}, unc=None, unit='deg',
                                                   paper2='sections/09_fleet_outlook.tex:7-8', **src6)
    fd = s7['field']
    scan = [k for k in fd if k in ('500', '700', '900', '1000', '1100')]
    for f, var in (('map', 'cv'), ('bow', 'p1')):
        N[f'field_scan_A_{f}'] = dict(value={v: rng([fd[k][var][v]['s68'] for k in scan]) for v in 'xy'}, unc=None,
                                      unit='deg', fields_gapA_Vcm=rng([fd[k]['E_gapA_Vcm'] for k in scan], 0),
                                      fields_design_Vcm=rng([fd[k]['E_design_Vcm'] for k in scan], 0),
                                      n_per_point=[fd[k]['cv']['x']['n'] for k in scan],
                                      note='drift HV 500-1100 V at 490 V, incl. the Run 1 operating point (1000 V)',
                                      paper2='sections/09_fleet_outlook.tex:10', **src6)
    N['field_scan_A_300V'] = dict(value={v: round(fd['300']['cv'][v]['s68'], 2) for v in 'xy'}, unc=None, unit='deg',
                                  field_gapA_Vcm=round(fd['300']['E_gapA_Vcm']), note='column outside the window; map not used',
                                  paper2='(TR T4: 2.0 deg at 100 V/cm on 30 mm)', **src6)
    g = s7['gain']
    lo = [k for k in g if g[k]['resist_V'] <= 505]
    hi = [k for k in g if g[k]['resist_V'] >= 510]
    for f, var in (('map', 'cv'), ('bow', 'p1')):
        N[f'gain_scan_A_{f}_425_505'] = dict(value={v: rng([g[k][var][v]['s68'] for k in lo]) for v in 'xy'}, unc=None,
                                             unit='deg', paper2='sections/09_fleet_outlook.tex:8-9', **src6)
        N[f'gain_scan_A_{f}_510_525'] = dict(value={v: rng([g[k][var][v]['s68'] for k in hi]) for v in 'xy'}, unc=None,
                                             unit='deg', paper2='sections/09_fleet_outlook.tex:8-9', **src6)
    N['gain_scan_A_scale_map'] = dict(value={v: rng([g[k]['cv'][v]['scale'] for k in lo], 3) for v in 'xy'}, unc=None,
                                      unit='', paper2='sections/09_fleet_outlook.tex:8-9', **src6)
    json.dump(out, open(os.path.join(HERE, 'results.json'), 'w'), indent=1, default=float)
    print('wrote', os.path.relpath(os.path.join(HERE, 'results.json'), REPO), len(N), 'numbers')
    for k in ('fleetfig_H0_range', 'fleetfig_H0_range_AB', 'fleetfig_W_map_range', 'fleetfig_pos_H0_um', 'fleetfig_pos_W_um',
              'field_scan_A_map', 'field_scan_A_bow', 'gain_scan_A_map_425_505', 'gain_scan_A_map_510_525',
              'gain_scan_A_bow_425_505', 'gain_scan_A_scale_map', 'angle_dep_A_map_within16', 'angle_dep_A_map_outer4',
              'angle_dep_B_map_within16', 'angle_dep_A_bow_within16'):
        print(k, N[k]['value'], N[k].get('fields_gapA_Vcm', ''))


if __name__ == '__main__':
    main()
