#!/usr/bin/env python3
"""summarize.py -- results.json: every number of the 2026-12-21 update of the §5 budget (UPDATE_2026-12-21.md), with its error,
script and inputs.  Reads results/floor_budget_{map,old_same,map40,map_all}.json (analyze_map1.py), results/measured_terms.json
(measured_terms.py) and the toy outputs $WORK_DATA/paper2_update/ws2/toy/{pillar_<det>_s<s0>.npy, subpitch_<det>.npz}."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
TOY = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws2', 'toy')
RADII = (0.0, 0.50, 0.625, 0.717, 0.75)
P = 0.78
CHD = {'A': 'det3', 'B': 'det2', 'C': 'det6', 'D': 'det7'}
R_MEAS = {'A': 0.627, 'B': 0.717}           # dead_<CH>.json R at 0.35 mm smear (Ø 1.25 / 1.43 mm)
rng = np.random.default_rng(5)


def s68(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a) & (np.abs(a) <= 5)]
    return float(np.percentile(np.abs(a - np.median(a)), 68)) if len(a) > 20 else float('nan')


def q(a, b):
    return float(np.sqrt(max(a * a - b * b, 0.0)))


def rnd(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def pillar_toy(det, s0=0.30):
    p = os.path.join(TOY, f'pillar_{det}_s{s0:.2f}.npy')
    if not os.path.exists(p):
        return None
    o = np.load(p)
    d = {r: o[:, 2 + 2 * i] for i, r in enumerate(RADII)}
    lost = {r: o[:, 3 + 2 * i] for i, r in enumerate(RADII)}
    out = dict(n=int(len(o)), s0_mm=s0, lattice_mm=4.49, floor_no_pillars=s68(d[0.0]), by_diameter={})
    idx = np.arange(len(o))
    for r in RADII[1:]:
        s, s_0 = s68(d[r]), s68(d[0.0])
        bs = []
        for _ in range(200):
            i = rng.choice(idx, len(idx))
            bs.append(s68(d[r][i]) ** 2 - s68(d[0.0][i]) ** 2)
        out['by_diameter'][f'{2 * r:.2f}'] = dict(s68=rnd(s), delta_s68sq_deg2=rnd(s * s - s_0 * s_0, 4), err=rnd(np.std(bs), 4),
                                                  quad_deg=rnd(np.sqrt(max(s * s - s_0 * s_0, 0))), mean_lost=rnd(np.nanmean(lost[r]), 4),
                                                  far5_frac=rnd(np.mean(~(np.abs(d[r]) <= 5)), 4))
    # the measured control's estimator applied to the toy: s68^2(all) - s68^2(least-shadowed 30 %) inside inclination bins, with the
    # event's realised charge loss standing in for the predicted shadow T
    tv = np.hypot(o[:, 0], o[:, 1])
    ab = np.digitize(tv, [.05, .1, .15, .2, .3])
    for r in RADII[1:]:
        dd, L = d[r], lost[r]

        def est(ix):
            num = den = 0.
            for b in np.unique(ab[ix]):
                sel = ix[ab[ix] == b]
                lo = sel[L[sel] <= np.quantile(L[sel], .3)]
                if len(lo) < 30:
                    continue
                num += len(sel) * (s68(dd[sel]) ** 2 - s68(dd[lo]) ** 2)
                den += len(sel)
            return num / den
        bs = [est(rng.choice(idx, len(idx))) for _ in range(100)]
        out['by_diameter'][f'{2 * r:.2f}'].update(control_estimator_deg2=rnd(est(idx), 4), control_estimator_err=rnd(np.std(bs), 4))
    return out


def phase_bins(ph, d, nb=6, nboot=150):
    e = np.linspace(0, 1, nb + 1)
    s, eb = [], []
    for a, b in zip(e[:-1], e[1:]):
        u = d[(ph >= a) & (ph < b)]
        u = u[np.abs(u) <= 5]
        s.append(s68(u))
        eb.append(float(np.std([s68(rng.choice(u, len(u))) for _ in range(nboot)])))
    s, eb = np.array(s), np.array(eb)
    w = 1 / eb ** 2
    m = (s * w).sum() / w.sum()
    s2 = s ** 2
    e2 = 2 * s * eb                                           # error of s68^2 per bin
    mod = float(np.sqrt(max(np.var(s2) - np.mean(e2 ** 2) * (nb - 1) / nb, 0)))   # rms of s68^2 over the bins, noise removed
    return dict(s68=[rnd(x) for x in s], err=[rnd(x) for x in eb], chi2=rnd((((s - m) / eb) ** 2).sum(), 1), dof=nb - 1,
                excess_over_best_third_deg2=rnd(s2.mean() - np.sort(s2)[:2].mean(), 4), s68sq_range=rnd(np.ptp(s2), 4),
                s68sq_rms_debiased_deg2=rnd(mod, 4), rel_rms_debiased=rnd(mod / s2.mean(), 3))


def subpitch_toy(det):
    p = os.path.join(TOY, f'subpitch_{det}.npz')
    if not os.path.exists(p):
        return None
    z = np.load(p)
    out = {}
    g = z['gauss'][:, 3] if 'gauss' in z.files else None
    for c in z.files:
        r = z[c]
        extra = {}
        if g is not None and c != 'gauss' and len(r) == len(g):   # same seeds: event-paired with the Gaussian control
            ix = np.arange(len(r))
            bs = []
            for _ in range(200):
                i = rng.choice(ix, len(ix))
                bs.append(s68(r[i, 3]) ** 2 - s68(g[i]) ** 2)
            extra = dict(delta_s68sq_vs_gauss_deg2=rnd(s68(r[:, 3]) ** 2 - s68(g) ** 2, 4), delta_err=rnd(np.std(bs), 4))
        out[c] = dict(**extra, n=int(len(r)), s68=rnd(s68(r[:, 3])), by_true_phase=phase_bins((r[:, 1] / P) % 1, r[:, 3]),
                      by_fit_phase=phase_bins((r[:, 2] / P) % 1, r[:, 3]), p0_s68_mm=rnd(s68(r[:, 2] - r[:, 1]), 4))
    return out


def _rng(vals, n=2):
    v = [x for x in vals if x is not None]
    return [round(min(v), n), round(max(v), n)]


def paper_numbers(b, M, PT, SP):
    """The numbers Paper II §5, the abstract and the conclusions cite, each with its error and source row of `budget`."""
    S = 'rerun/paper1_floor/update_2026-12-21/'
    g = lambda ch, role, p, k: b[f'{ch}|{role}|{p}'][k]
    out = {}
    for ch in ('A', 'B'):
        for p in 'xy':
            out[f'measured_{ch}_{p.upper()}'] = dict(
                value=[g(ch, 'calib', p, 'measured'), g(ch, 'headline', p, 'measured')],
                err=[g(ch, 'calib', p, 'measured_err'), g(ch, 'headline', p, 'measured_err')], unit='deg',
                what='s68 (|d|<=5), map1 CV angles, ig events inside the map domain; [calibration row, headline row]',
                script=S + 'analyze_map1.py --arm map', json='results/floor_budget_map.json')
    out['floor_exact'] = dict(value=dict(A=b['A|calib|x']['floor_exact'], B=b['B|calib|x']['floor_exact']), unit='deg',
                              what='toy with its exact model (sigma0 0.238), bench angle weights', script='budget_pass1.json floor')
    out['floor_sigma0_030'] = dict(value=dict(A=rnd(PT['A']['floor_no_pillars']), B=rnd(PT['B']['floor_no_pillars'])), unit='deg',
                                   what='pillar toy without pillars, sigma0 0.30 in generation and fit, bench angle mix', script=S + 'pillar_toy.py')
    out['ratio_measured_to_floor'] = dict(
        value={f'{ch}_{p.upper()}': [g(ch, 'calib', p, 'ratio_measured_to_floor'), g(ch, 'headline', p, 'ratio_measured_to_floor')]
               for ch in ('A', 'B') for p in 'xy'},
        range=_rng([g(ch, r, p, 'ratio_measured_to_floor') for ch in 'AB' for r in ('calib', 'headline') for p in 'xy']),
        what='measured / exact-model floor', script=S + 'summarize.py')
    out['remainder_clean_X'] = dict(
        value={ch: [g(ch, 'calib', 'x', 'remainder_clean'), g(ch, 'headline', 'x', 'remainder_clean')] for ch in 'AB'},
        err={ch: [g(ch, 'calib', 'x', 'remainder_clean_err'), g(ch, 'headline', 'x', 'remainder_clean_err')] for ch in 'AB'},
        range=_rng([g(ch, r, 'x', 'remainder_clean') for ch in 'AB' for r in ('calib', 'headline')]), unit='deg',
        what='sqrt(s68_clean^2 - toy_all^2 - 0.05^2), clean = ladder step topo', script=S + 'analyze_map1.py --arm map')
    out['remainder_clean_Y'] = dict(
        lower={ch: [g(ch, 'calib', 'y', 'remainder_clean'), g(ch, 'headline', 'y', 'remainder_clean')] for ch in 'AB'},
        upper={ch: [g(ch, 'calib', 'y', 'remainder_clean_vs_exact_floor'), g(ch, 'headline', 'y', 'remainder_clean_vs_exact_floor')] for ch in 'AB'},
        unit='deg', what='lower: against the Y toy (an upper estimate of the toy); upper: against the exact-model floor',
        script=S + 'analyze_map1.py --arm map')
    out['pillar_term_toy'] = dict(
        value={'A_d1.25': PT['A']['by_diameter']['1.25']['delta_s68sq_deg2'], 'B_d1.43': PT['B']['by_diameter']['1.43']['delta_s68sq_deg2']},
        err={'A_d1.25': PT['A']['by_diameter']['1.25']['err'], 'B_d1.43': PT['B']['by_diameter']['1.43']['err']},
        quad_deg={'A': PT['A']['by_diameter']['1.25']['quad_deg'], 'B': PT['B']['by_diameter']['1.43']['quad_deg']},
        bracket_d1_to_1p5_deg2=_rng([PT[c]['by_diameter'][d]['delta_s68sq_deg2'] for c in 'AB' for d in ('1.00', '1.50')], 3),
        bracket_d1_to_1p5_quad_deg=_rng([PT[c]['by_diameter'][d]['quad_deg'] for c in 'AB' for d in ('1.00', '1.50')]),
        unit='deg2', what='s68^2(with pillars) - s68^2(without), event-paired, triangular 4.49 mm, sigma0 0.30, X fit',
        script=S + 'pillar_toy.py')
    out['pillar_term_measured'] = dict(
        value={f'{ch}_{p.upper()}': M[ch][p]['pillar']['excess_deg2'] for ch in 'AB' for p in 'xy'},
        err={f'{ch}_{p.upper()}': M[ch][p]['pillar']['excess_err'] for ch in 'AB' for p in 'xy'},
        toy_same_estimator={'A': PT['A']['by_diameter']['1.25']['control_estimator_deg2'], 'B': PT['B']['by_diameter']['1.43']['control_estimator_deg2']},
        unit='deg2', what='s68^2(all) - s68^2(least-shadowed 30 %) in inclination bins, clean map-arm events',
        script=S + 'measured_terms.py')
    out['remainder_clean_X_after_pillars'] = dict(
        value={ch: [g(ch, 'calib', 'x', 'remainder_clean_after_pillars'), g(ch, 'headline', 'x', 'remainder_clean_after_pillars')] for ch in 'AB'},
        range=_rng([g(ch, r, 'x', 'remainder_clean_after_pillars') for ch in 'AB' for r in ('calib', 'headline')]), unit='deg',
        script=S + 'summarize.py')
    out['pillar_share_of_X_remainder2'] = dict(
        value={ch: [rnd(PT[ch]['by_diameter'][{'A': '1.25', 'B': '1.43'}[ch]]['delta_s68sq_deg2'] / g(ch, r, 'x', 'remainder_clean') ** 2, 2)
                    for r in ('calib', 'headline')] for ch in 'AB'}, script=S + 'summarize.py')
    out['remainder_clean_Y_after_pillars'] = dict(
        lower={ch: [g(ch, 'calib', 'y', 'remainder_clean_after_pillars'), g(ch, 'headline', 'y', 'remainder_clean_after_pillars')] for ch in 'AB'},
        upper={ch: [g(ch, 'calib', 'y', 'remainder_clean_vs_exact_floor_after_pillars'), g(ch, 'headline', 'y', 'remainder_clean_vs_exact_floor_after_pillars')]
               for ch in 'AB'}, unit='deg', script=S + 'summarize.py')
    if SP.get('A'):
        out['subpitch_A_X'] = dict(
            data_chi2=M['A']['x']['subpitch_fit']['chi2'], data_rms_deg2=M['A']['x']['subpitch_fit']['s68sq_rms_debiased_deg2'],
            data_s68=M['A']['x']['subpitch_fit']['s68'],
            toy_rms_deg2={c: v['by_fit_phase']['s68sq_rms_debiased_deg2'] for c, v in SP['A'].items()},
            toy_rms_true_phase_deg2={c: v['by_true_phase']['s68sq_rms_debiased_deg2'] for c, v in SP['A'].items()},
            toy_chi2={c: v['by_fit_phase']['chi2'] for c, v in SP['A'].items()},
            imaging_cost_deg2={c: v.get('delta_s68sq_vs_gauss_deg2') for c, v in SP['A'].items()},
            what='rms over six sub-pitch bins of s68^2, noise removed; data |tan_ref_x|<0.15 clean map-arm events of A',
            script=S + 'measured_terms.py, subpitch_toy.py')
    return out


def main():
    B = {a: json.load(open(os.path.join(RES, f'floor_budget_{a}.json'))) for a in ('map', 'old_same', 'map40', 'map_all')}
    M = json.load(open(os.path.join(RES, 'measured_terms.json')))
    old = json.load(open(os.path.join(HERE, '..', 'results', 'floor_budget.json')))
    PT = {ch: pillar_toy(CHD[ch]) for ch in ('A', 'B')}
    PT038 = pillar_toy('det3', 0.238)
    SP = {ch: subpitch_toy(CHD[ch]) for ch in ('A', 'B')}
    budget = {}
    for ch, det in CHD.items():
        for role in ('calib', 'headline'):
            k = f'{det}|{role}'
            if k not in B['map']:
                continue
            for p in 'xy':
                v = B['map'][k]['views'][p]
                st = {L['step']: L for L in v['ladder']}
                vo = B['old_same'][k]['views'][p]
                sto = {L['step']: L for L in vo['ladder']}
                o10 = old[k]['views'][p]
                fe = B['map'][k]['floor_exact'][p]
                toy = v['toy_all']
                cl, cle = st['topo']['s68'], st['topo']['err']
                row = dict(chamber=ch, det=det, role=role, key=B['map'][k]['key'], view=p.upper(),
                           measured=rnd(v['measured']), measured_err=rnd(v['measured_err']), n=v['n'],
                           toy_all=rnd(toy), toy_src=v['toy_src'], floor_exact=rnd(fe), U=rnd(v['U']),
                           clean_s68=rnd(cl), clean_err=rnd(cle), clean_n=st['topo']['n'],
                           remainder_clean=rnd(v['U_cond']), remainder_clean_err=rnd(cl * cle / max(v['U_cond'], 1e-3)),
                           remainder_clean_vs_exact_floor=rnd(q(q(cl, fe), 0.05)),
                           ratio_measured_to_floor=rnd(v['measured'] / fe), ratio_clean_to_floor=rnd(cl / fe),
                           shares_of_U2={L['step']: rnd(L['delta2'] / max(v['U'] ** 2, 1e-9), 2) for L in v['ladder'][1:]},
                           chi2_select_share_data=rnd(v['chi2_select_share_data'], 2), chi2_select_share_toy=rnd(v['chi2_select_share_toy'], 2),
                           fine_rms=rnd(np.sqrt(max(v['fine_cov'], 0))), nonlin_rms=rnd(np.sqrt(max(v['nonlin_cov'], 0))),
                           xy_corr=rnd(B['map'][k]['xy_corr']),
                           angle_form_toylike=v['angle_form_toylike'],
                           old_same_events=dict(measured=rnd(vo['measured']), clean_s68=rnd(sto['topo']['s68']), remainder_clean=rnd(vo['U_cond'])),
                           old_10_31=dict(measured=rnd(o10['measured']), remainder_clean=rnd(o10['U_cond'])),
                           map40_measured=rnd(B['map40'][k]['views'][p]['measured']),
                           map_all_measured=rnd(B['map_all'][k]['views'][p]['measured']))
                # the pillar term (the toy at the chamber's measured diameter, X fit, applied to both views) and the measured control
                if ch in PT and PT[ch]:
                    pt = PT[ch]['by_diameter'][f'{2 * R_MEAS[ch]:.2f}']
                    toy_p = float(np.sqrt(toy ** 2 + max(pt['delta_s68sq_deg2'], 0)))
                    row['pillar_toy_delta_deg2'] = pt['delta_s68sq_deg2']
                    row['toy_all_with_pillars'] = rnd(toy_p)
                    row['remainder_clean_after_pillars'] = rnd(q(q(cl, toy_p), 0.05))
                    row['remainder_clean_vs_exact_floor_after_pillars'] = rnd(
                        q(q(cl, float(np.sqrt(fe ** 2 + max(pt['delta_s68sq_deg2'], 0)))), 0.05))
                    mt = M[ch][p]['pillar']
                    row['pillar_measured_excess_deg2'] = rnd(mt['excess_deg2'], 4)
                    row['pillar_measured_excess_err'] = rnd(mt['excess_err'], 4)
                budget[f'{ch}|{role}|{p}'] = row
    for ch in M:
        for p in 'xy':
            for key in ('subpitch_fit', 'subpitch_ref'):
                t = M[ch][p][key]
                s_, e_ = np.array(t['s68']), np.array(t['err'])
                s2, e2 = s_ ** 2, 2 * s_ * e_
                mod = float(np.sqrt(max(np.var(s2) - np.mean(e2 ** 2) * 5 / 6, 0)))
                t['s68sq_rms_debiased_deg2'], t['rel_rms_debiased'] = rnd(mod, 4), rnd(mod / s2.mean(), 3)
                if key == 'subpitch_fit':
                    print('data', ch, p, key, [rnd(x) for x in s_], 'chi2', rnd(t['chi2'], 1), 'rms', rnd(mod, 4), 'rel', rnd(mod / s2.mean(), 3))
    res = dict(
        description='Paper II §5 budget on the map1 angles (2026-12-21). Convention: FD s68 over |d| <= 5 deg, ig sample, map1 '
                    'five-time-block CV angle where the map is used, run line removed, no 40 mm cells; remainder = '
                    'sqrt(s68^2 - toy^2 - 0.05^2) on the clean (topo) step. Y toy_all is an upper estimate (X generation '
                    'fitted as Y), so the Y remainder against it is a lower estimate; remainder_clean_vs_exact_floor is the '
                    'upper one.',
        scripts=dict(budget='rerun/paper1_floor/update_2026-12-21/analyze_map1.py',
                     measured='rerun/paper1_floor/update_2026-12-21/measured_terms.py',
                     pillar_toy='rerun/paper1_floor/update_2026-12-21/pillar_toy.py',
                     subpitch_toy='rerun/paper1_floor/update_2026-12-21/subpitch_toy.py',
                     summary='rerun/paper1_floor/update_2026-12-21/summarize.py'),
        inputs=dict(frames='EOS cosmic_bench/x17rerun/paper1_floor/frames (copy $WORK_DATA/paper2_update/ws2/frames)',
                    map1='$WORK_DATA/claude-jobs/d006ab29/map1 (EOS Analysis_pass1/<row>/wft/map1) via rerun/calib/phimap/map1/angles_cv.py',
                    toy_X='rerun/model_audit/followups/fd_floor_realism/results/budget_pass1.json',
                    toy_Y='rerun/paper1_floor/results/ytoy.json',
                    pillars='detector_rnd/pillars (hex_<CH>.json, dead_<CH>.json in /media/ucla/work/pillars)',
                    imaging='papers/paper2/hits_daq/results/coupling_imaging_kernel.json'),
        paper_numbers=paper_numbers(budget, M, PT, SP), budget=budget, measured_terms=M, pillar_toy=PT, pillar_toy_det3_s0238=PT038, subpitch_toy=SP)
    json.dump(res, open(os.path.join(HERE, 'results.json'), 'w'), indent=1)
    for k, r in budget.items():
        print(k, {kk: r.get(kk) for kk in ('measured', 'toy_all', 'floor_exact', 'clean_s68', 'remainder_clean', 'remainder_clean_vs_exact_floor',
                                           'ratio_measured_to_floor', 'pillar_toy_delta_deg2', 'pillar_measured_excess_deg2',
                                           'remainder_clean_after_pillars', 'remainder_clean_vs_exact_floor_after_pillars', 'remainder_clean_after_pillars_and_subpitch')})
    for ch, v in PT.items():
        print('pillar toy', ch, v and {k: (x['delta_s68sq_deg2'], x['err'], x['quad_deg']) for k, x in v['by_diameter'].items()}, v and v['floor_no_pillars'])
    for ch, v in SP.items():
        if v:
            for c, x in v.items():
                print('subpitch', ch, c, x['s68'], x.get('delta_s68sq_vs_gauss_deg2'), x.get('delta_err'), 'true', x['by_true_phase']['s68'], x['by_true_phase']['chi2'],
                      x['by_true_phase']['s68sq_rms_debiased_deg2'], '| fit', x['by_fit_phase']['s68'], x['by_fit_phase']['chi2'],
                      x['by_fit_phase']['s68sq_rms_debiased_deg2'], x['by_fit_phase']['rel_rms_debiased'])


if __name__ == '__main__':
    main()
