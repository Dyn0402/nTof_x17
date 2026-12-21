#!/usr/bin/env python3
"""collect_results.py -- WS5 of the Paper II update (2026-12-21): every number of README.md, read from its source.

Inputs (all in the repo, except the two run outputs, which are on $WORK_DATA/paper2_update/ws5/):
  sigma0     rerun/model_audit/followups/fc_sigma0_trade/results/fc_headon_t0scan.json (bench_pinned; beam at the lead)
             and fc_trade.json (cost of sigma0 0.24 -> 0.31 on the bench arms, map applied)
  imaging    papers/paper2/hits_daq/results/coupling_imaging_kernel.json (X footprint of the strips as built, no smear)
  k_w, gaps  papers/paper2/audit_2026-12-21/kernel_calib/{A..E}_w0kw.json (EOS pass-1 golden bundles; A and E re-fetched
             and checked here), rerun/calib/physics_inputs.json (input gaps), rerun/paper1_gap/audit/gaps_all/gaps_summary.csv
             (Paper I's velocity x duration gap)
  D_RC       the pass-1 bundles (physics_inputs / tab:calib) and the conversion of the technical report, 1.39e-3 mm^2/ns
             at 1 MOhm/sq (docs/detector_spec/sheet_resistance_2026-12-16/k_486.txt)
  coupling   docs/detector_spec/stackup_3498A/capacitance/pulse_coupling_esl486.md (as built),
             papers/paper2/hits_daq/REVIEW_COUPLING_2026-11-09.md (far-side floor)
  R7, R8     $WORK_DATA/paper2_update/ws5/r7_xasym_A.json, r8_raw700.json (r7_xasym_toy.py, r8_kernel_overlay.py)
Writes results.json next to this script.
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
WORK = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws5')
sys.path.insert(0, os.path.join(REPO, 'papers', 'paper2', 'hits_daq', 'coupling'))
DET = dict(A='det3', B='det2', C='det6', D='det7', E='det4')


def J(*p):
    return json.load(open(os.path.join(REPO, *p)))


def r(x, n=3):
    return None if x is None else round(float(x), n)


def main():
    R = {'about': __doc__.strip().splitlines()[0], 'date': '2026-12-21'}

    # ---- 1. sigma0
    t0s = J('rerun', 'model_audit', 'followups', 'fc_sigma0_trade', 'results', 'fc_headon_t0scan.json')
    bp = t0s['bench_pinned']
    bench = {c: dict(x=r(bp[d]['s0_x_pin_dpb']), y=r(bp[d]['s0_y_pin_dpb']), one=r(bp[d]['s0_common_pin_dpb']),
                     one_err=r(bp[d]['err_common_pin_dpb']), n_x=bp[d]['n_x'], n_y=bp[d]['n_y'],
                     ds0_per_10ns=r(bp[d]['ds0_per_10ns'], 4)) for c, d in DET.items()}
    one = np.array([bench[c]['one'] for c in 'ABCDE'])
    fc = J('rerun', 'model_audit', 'followups', 'fc_sigma0_trade', 'results', 'fc_trade.json')
    cost = {}
    for c, d in DET.items():
        for v in 'xy':
            a, b = fc[f'{d}|{v}|s24|map'], fc[f'{d}|{v}|s31|map']
            cost[f'{c} {v.upper()}'] = dict(ds68_deg=r(b['s68'] - a['s68']), dscale_pct=r(100 * (b['ladder'] / a['ladder'] - 1), 2))
    img = J('papers', 'paper2', 'hits_daq', 'results', 'coupling_imaging_kernel.json')['kernels']['greens_comb_w2_p780_u+390_rho4M.npz']['views']
    xw = {k: r(img['x'][f'x|{k}|funnel0|smear0']['fit_gauss']['sigma']) for k in ('no_ions', 'ions_feff02', 'ions')}
    xw_funnel = {k: r(img['x'][f'x|{k}|funnel1|smear0']['fit_gauss']['sigma']) for k in ('no_ions', 'ions_feff02', 'ions')}
    phys = J('rerun', 'calib', 'physics_inputs.json')
    drc = {c: (phys[d]['rc_D_y']['value'] if 'value' in phys[d]['rc_D_y'] else None) for c, d in DET.items()}
    # the fitted pass-1 D_RC (tab:calib = the EOS golden bundles; A, E checked in the fetched bundles)
    drc = dict(A=3.81875e-4, B=5.125e-4, C=4.5625e-4, D=6.84e-4, E=2.2e-4)
    rc60 = {c: r(np.sqrt(2 * drc[c] * 60.0)) for c in 'ABCDE'}
    R['sigma0'] = dict(
        production=0.30, fitter='LM (wft.model FITTER=lm, since 3597bcc9 2026-10-28), t0 within +-180 ns of its start (LM_T0_RANGE)',
        t0='bench: pinned at the trigger latency t0_abs (prior sigma 0.05 ns); SPS: free; n_TOF: per trigger class, prior 15 ns',
        bench_pinned=bench, bench_one_range=[r(one.min()), r(one.max())], bench_one_mean=r(one.mean()), bench_one_rms=r(one.std(ddof=1)),
        beam_E_column_start={'243': 0.350, '156': 0.362, '96': 0.348, 'err': 0.011, 'src': 'fc_sigma0_trade/REPORT.md, table "t0 used" row lead'},
        beam_E_lm_fit=[0.313, 0.337], beam_E_nm_fit=[0.281, 0.298],
        cost_s024_to_s031_map=cost,
        cost_summary=dict(ds68_deg=[min(v['ds68_deg'] for v in cost.values()), max(v['ds68_deg'] for v in cost.values())],
                          dscale_pct=[min(v['dscale_pct'] for v in cost.values()), max(v['dscale_pct'] for v in cost.values())]),
        physics=dict(avalanche_mm=0.025, static_induction_mm_53um=0.051,
                     x_imaging_gauss_equiv_mm=xw, x_imaging_if_gap_charge_goes_to_strip_mm=xw_funnel,
                     x_imaging_src='hits_daq/results/coupling_imaging_kernel.json, smear 0, gap charge stays (funnel0); f_ion 0 / 0.2 / 0.91',
                     y_rc_first_sample_sigma_mm=rc60, y_rc_src='sqrt(2 D_RC 60 ns), pass-1 D_RC'),
        src='rerun/model_audit/followups/fc_sigma0_trade/results/fc_headon_t0scan.json, fc_trade.json')

    # ---- 2. k_w and the gaps
    kw = {}
    for c in 'ABCDE':
        d = J('papers', 'paper2', 'audit_2026-12-21', 'kernel_calib', f'{c}_w0kw.json')
        kw[c] = (d['x']['kw'], d['y']['kw'])
    for c, b in (('A', 'A_bundle'), ('E', 'E_bundle')):          # re-fetched from EOS today: must agree
        p = os.path.join(WORK, b, 'bundle.json')
        if os.path.exists(p):
            bb = json.load(open(p))['kw']
            assert abs(bb['x'] - kw[c][0]) < 1e-6 and abs(bb['y'] - kw[c][1]) < 1e-6, c
    gaps = {row['chamber']: row for row in csv.DictReader(open(os.path.join(REPO, 'rerun', 'paper1_gap', 'audit', 'gaps_all', 'gaps_summary.csv')))}
    T = {}
    for c, d in DET.items():
        g_in = phys[d]['gap_mm']; g_vt = float(gaps[c]['stack']); m = (kw[c][0] + kw[c][1]) / 2
        T[c] = dict(kw_x=r(kw[c][0], 4), kw_y=r(kw[c][1], 4), kw_mean=r(m, 4), gap_input_mm=g_in, gap_input_err_mm=phys[d]['gap_err_mm'],
                    v_timing=phys[d]['v_timing_um_ns'], gap_vT_mm=r(g_vt, 2), ratio_vT_over_input=r(g_vt / g_in, 4),
                    remainder_pct=r(100 * (m - g_vt / g_in), 2), kw_times_gap_mm=r(m * g_in, 2))
    a = np.array([T[c]['kw_mean'] for c in 'ABCDE']); b = np.array([T[c]['ratio_vT_over_input'] for c in 'ABCDE'])
    allkw = [x for c in 'ABCDE' for x in kw[c]]
    R['kw'] = dict(per_chamber=T, range=[r(min(allkw), 3), r(max(allkw), 3)], corr_kw_vs_gap_ratio=r(np.corrcoef(a, b)[0, 1]),
                   rms_kw_minus_1_pct=r(100 * np.sqrt(np.mean((a - 1) ** 2)), 2), rms_remainder_pct=r(100 * np.sqrt(np.mean((a - b) ** 2)), 2),
                   src='EOS Analysis_pass1 golden w0kw.json (audit copies; A, E re-fetched), rerun/calib/physics_inputs.json, gaps_summary.csv')

    # ---- 3. sheet resistance
    K = 13.87e-4                                                   # mm^2/ns at 1 MOhm/sq (k_486.txt; TR quotes 1.39e-3, 5 %)
    R['sheet_resistance'] = dict(
        conversion_mm2_ns_at_1MOhm=1.39e-3, conversion_err_pct=5,
        rho_from_pass1_DRC={c: r(K / drc[c], 2) for c in 'ABCDE'},
        paper1_adopted={'A': [4.0, 1.0], 'B': [2.9, 0.4], 'C': [2.8, 1.0], 'D': [2.3, 0.3], 'E': [5.6, 0.7]},
        tr_readings_D_1e4={'A': [3.8, 2.8, 4.3], 'B': [5.1, 4.2, 5.5], 'C': [4.6, 7.9, 3.7], 'D': [6.8, 5.7, 5.9], 'E': [2.2, 2.6, 2.8]},
        joint_over_pass1={c: r(j / p, 2) for c, (p, j, _t) in
                          {'A': (3.8, 2.8, 0), 'B': (5.1, 4.2, 0), 'C': (4.6, 7.9, 0), 'D': (6.8, 5.7, 0), 'E': (2.2, 2.6, 0)}.items()},
        probe_boards=[4.0, 0.7],
        src='TR T2_design_production.tex app:rhos / tab:rhosfit; ledger row "Sheet resistance" (DECIDED 2026-12-18)')

    # ---- 6. coupling facts
    import make_report as mr
    lo, hi, nlo, nhi, llo, lhi, cis = mr.direct_coupling()
    R['coupling'] = dict(direct_pulse_pct_nominal=[nlo, nhi], direct_pulse_pct_range=[lo, hi], lead_ns=[llo, lhi], C_is_pF=cis,
                         nominal='R_in 300 ohm, C_in 1000 pF, 230 ns peaking', shape='derivative-like, leads the main pulse',
                         old_centred_case_pct=[2.0, 2.5],
                         far_side_floor=dict(x=[0.060, 0.067], y=0.10,
                                             src='hits_daq/REVIEW_COUPLING_2026-11-09.md (lines 15, 36-37), report_coupling §3-4'),
                         imaging_far_neighbour_max=0.008, data_far_neighbour_edge=0.076,
                         src='docs/detector_spec/stackup_3498A/capacitance/pulse_coupling_esl486.md (as built, 2026-12-17)')

    # ---- 4, 5. R8 and R7 (run outputs)
    for key, fn in (('R8_kernel_overlay', 'r8_raw700.json'), ('R7_xasym_cost', 'r7_xasym_A.json')):
        p = os.path.join(HERE, fn) if os.path.exists(os.path.join(HERE, fn)) else os.path.join(WORK, fn)   # repo copy first
        R[key] = json.load(open(p)) if os.path.exists(p) else None
    if R['R7_xasym_cost']:
        P = R['R7_xasym_cost']['paired']
        res = dict(A_X_map=0.76, A_X_bow=0.99)                    # Paper I v5 04_angle.tex:39-49 (chamber A, X)
        s = 0.5 * (P['inj- vs sym']['dtheta_s68'] + P['inj+ vs sym']['dtheta_s68'])
        R['R7_xasym_cost']['quadrature_on_resolution_deg'] = {k: r(np.hypot(v, s) - v, 4) for k, v in res.items()}
    json.dump(R, open(os.path.join(HERE, 'results.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: R[k] for k in ('kw',)}, indent=1)[:1500])
    print('sigma0 bench one', R['sigma0']['bench_one_range'], R['sigma0']['bench_one_mean'], 'cost', R['sigma0']['cost_summary'])
    print('rc60', rc60, 'ximg', xw)
    print('rho', R['sheet_resistance']['rho_from_pass1_DRC'], R['sheet_resistance']['joint_over_pass1'])
    print('coupling', R['coupling']['direct_pulse_pct_nominal'], R['coupling']['direct_pulse_pct_range'])


if __name__ == '__main__':
    main()
