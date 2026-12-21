#!/usr/bin/env python3
"""ratio_conventions.py -- WS3 step 2: the known-angle ratio of chamber E in each convention, CF4 and run 60 apart.

Input: rerun/paper1_spsfigs/results/known_angle.json (tan_known.py on the pass tables): per rotated row the median
inclined-view tan of the pass, rescaled to the column velocity v_col = 28.8 mm / T_prod, where T_prod is the mean of
the X and Y box durations of vbox.py.  The pass tangent is tan = 1e3 w / (k_w,Y v) with chamber E's bench k_w,Y =
0.96086 (checked on run63 d675: 1e3 w / (tan v) = 0.96086 on every plane).  So the stored ratio is

    R_c = |tan_y_column| / tan(25.4 deg) = 1e3 w T_prod / (k_w,Y * 28.8 mm) / tan(25.4 deg)        (c) as now

The other conventions follow by arithmetic on R_c:
  (b) no bench factor, E's geometric gap g = 28.6 +- 0.5 mm:  tan = 1e3 w T / g
          R_b = R_c * k_w,Y * 28.8 / g
  (a) the bench angle scale carried over.  On the bench the angle scale is the velocity v_ang = k_w,Y * 33.0 um/ns
      (k_w measured against M3 with the bundle velocity 33.0).  Per unit column duration this is the 'angle gap'
      g_ang = v_ang * T_bench; carried to the beam, tan = 1e3 w T_beam / g_ang.  k_w cancels:
          R_a = R_c * (T_beam / T_prod) * 28.8 / (33.0 * T_bench[us])
      T_bench and T_beam must come from the same estimator (t_estimators.py).  E's geometric gap cancels too; what is
      left is the assumption that the gap is the same on the bench and in the beam, which the two geometric
      measurements bound at 0.5 mm (rerun/det4_gap/README.md: bench Y 28.6 +- 0.5, SPS extent 28.1-28.9 at the ZS
      floor).  That 1.7 % is carried as the 'gap' term of (a), the same size as the gap term of (b).
Errors: per group the mean, the sample standard deviation (rms, ddof = 1) and the error of the mean (rms / sqrt n);
then the correlated terms (the gap 1.75 %; in (a) also T_bench) added in quadrature to the error of the mean.
Since WS4 (2026-12-21) the CF4/run-60 rows are refitted with the Magboltz D_p: the slope factor s_y of each setting
multiplies R_c, and so every convention (the column durations do not depend on D_p).  results.json holds the new
values at the top level and the pass values (bench D_p 0.020) under 'bench_Dp'.
Writes results.json (this folder).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
KA = os.path.join(REPO, 'rerun', 'paper1_spsfigs', 'results', 'known_angle.json')
TE = os.path.join(HERE, 'results_t_estimators.json')
WS4 = os.path.join(HERE, '..', 'ws4_cf4_dp', 'results', 'results.json')
KW_Y = 0.9608639429304104          # Analysis_pass1/mx17_det4_day_6-24-26/long_run/mx17_4/wft/calib_bundle/w0kw.json
V_BUNDLE = 33.0                    # rerun/calib/physics_inputs.json det4 v_timing_um_ns (the bundle v k_w is relative to)
T_INPUT = 30.48 / 33.0             # us: the bench T behind v_timing (gap_input / v), S4 closure 924.1 ns
G_SPS_COL = 28.8                   # mm, the gap in v_col (tan_known.py, vbox.py)
G_GEOM, G_ERR = 28.6, 0.5          # mm, E's geometric gap (rerun/det4_gap/README.md, ledger section 4)
TAN = np.tan(np.radians(25.4))


def stats(r, corr):
    r = np.asarray(r, float); n = len(r); m = float(r.mean()); sd = float(r.std(ddof=1)) if n > 1 else float('nan')
    em = sd / np.sqrt(n)
    c = float(np.sqrt(sum((m * f) ** 2 for f in corr.values())))
    return dict(n=n, mean=round(m, 4), rms=round(sd, 4), err_mean=round(em, 4),
                corr_terms={k: round(m * f, 4) for k, f in corr.items()}, err_total=round(float(np.hypot(em, c)), 4),
                rows=[round(float(x), 4) for x in r])


def compute(S):
    """S: {row key: slope factor s_y} applied to every convention (None = the pass, bench D_p)."""
    K = json.load(open(KA))['rows']
    TEst = json.load(open(TE))
    rows = {k: o for k, o in K.items() if o.get('tan_y_column') is not None and o['stage_deg'] == 25.4
            and o['field_Vcm'] >= 190}
    assert len(rows) == 13, len(rows)
    groups = {'CF4 (5 settings, Ar/CF4/iC4H10 88/10/2)': [k for k, o in rows.items() if 'CF4/iso' in o['gas']],
              'run 60 (8 settings, CO2 -> CF4 change)': [k for k, o in rows.items() if o['gas'].startswith('Ar/CO2->CF4')],
              'all 13': list(rows)}
    Rc = {k: abs(o['tan_y_column']) / TAN * (S[k] if S else 1.0) for k, o in rows.items()}
    Tprod = {k: G_SPS_COL * 1e3 / o['v_col'] for k, o in rows.items()}          # ns

    # ---- the beam-side estimator factors f = T_beam(estimator) / T_prod, per CF4 row (t_estimators.py)
    b = TEst['bench']['det4_golden_X_mask_in30_unsat']
    est_bench = {'xwidth': b['xwidth'], 'box_beamstack': b['box_beamstack'], 'box_aligned': b['box_aligned'],
                 'flat_aligned': b['flat_aligned']}
    beam_key = {'xwidth': 'xwidth_X_intime', 'box_beamstack': 'box_beamstack_X_intime', 'box_aligned': 'box_aligned_X_intime',
                'flat_aligned': 'flat_aligned_X_intime'}
    fac = {e: {} for e in beam_key}
    for k in rows:
        s = TEst['sps'].get(k)
        if s:
            for e, bk in beam_key.items():
                fac[e][k] = s[bk]['T'] / Tprod[k]
    # run-60 rows have no cache here: they take the mean CF4 factor, with its rms as an extra correlated term
    fmean = {e: (float(np.mean(list(v.values()))), float(np.std(list(v.values()), ddof=1))) for e, v in fac.items()}

    out = dict(about=__doc__.split('\n\n')[0], script='papers/paper2/update_2026-12-21/ws3_known_angle/ratio_conventions.py',
               inputs=dict(known_angle=os.path.relpath(KA, REPO), t_estimators=os.path.relpath(TE, REPO),
                           kw_y=KW_Y, v_bundle=V_BUNDLE, T_input_ns=T_INPUT * 1e3, g_sps_col=G_SPS_COL, g_geom=G_GEOM,
                           g_err=G_ERR, T_bench_xwidth_ns=b['xwidth']['T'], T_bench_xwidth_err=b['xwidth']['T_err']),
               estimator_factors={e: dict(per_row={k: round(v, 4) for k, v in fac[e].items()}, mean=round(fmean[e][0], 4),
                                          rms=round(fmean[e][1], 4)) for e in fac},
               conventions={})
    gerr = G_ERR / G_GEOM
    conv = {}
    # (c) as now, and as now with the 28.6 mm gap in v_col (README:58)
    conv['c_as_now'] = ({k: Rc[k] for k in rows}, {}, 'R_c: tan_known.py as published (28.8 mm, bench k_w,Y)')
    conv['c_as_now_g28.6'] = ({k: Rc[k] * G_SPS_COL / G_GEOM for k in rows}, {'gap': gerr},
                              'as now with v_col on 28.6 mm (README); still carries 1/k_w')
    # (b) no bench factor
    conv['b_no_bench_factor'] = ({k: Rc[k] * KW_Y * G_SPS_COL / G_GEOM for k in rows}, {'gap': gerr},
                                 'tan = 1e3 w T_prod / 28.6 mm; T_prod = vbox (mean X,Y box)')
    # (a) bench angle scale carried over: as the audit (production beam T, bench input T) and with one estimator
    conv['a_audit_Tinput'] = ({k: Rc[k] * G_SPS_COL / (V_BUNDLE * T_INPUT) for k in rows}, {'gap transfer': gerr},
                              'beam T = vbox (box, mean X,Y), bench T = 923.6 ns (input; x_width estimator)')
    Tb = b['xwidth']['T'] / 1e3
    conv['a_mixed_Txw'] = ({k: Rc[k] * G_SPS_COL / (V_BUNDLE * Tb) for k in rows},
                           {'gap transfer': gerr, 'T_bench': b['xwidth']['T_err'] / b['xwidth']['T']},
                           'beam T = vbox (box, mean X,Y), bench T = x_width 932.1 ns (Paper I v x T): mixed estimators')
    for e in beam_key:
        Tbe = est_bench[e]['T'] / 1e3
        vals = {k: Rc[k] * fac[e].get(k, fmean[e][0]) * G_SPS_COL / (V_BUNDLE * Tbe) for k in rows}
        conv[f'a_same_estimator_{e}'] = (vals, {'gap transfer': gerr, 'T_bench': est_bench[e]['T_err'] / est_bench[e]['T']},
                                         f'beam T and bench T both by {e} on the head-on X view (beam: in-time sample); '
                                         'run-60 rows take the mean CF4 factor')
        conv[f'b_beam_estimator_{e}'] = ({k: Rc[k] * KW_Y * G_SPS_COL / G_GEOM * fac[e].get(k, fmean[e][0]) for k in rows},
                                         {'gap': gerr}, f'(b) with the beam T from {e} on the in-time head-on X sample')
    for name, (vals, corr, how) in conv.items():
        out['conventions'][name] = dict(how=how)
        for g, keys in groups.items():
            c = dict(corr)
            if name.startswith('a_same') and any(k not in fac[name.split('estimator_')[1]] for k in keys):
                c['estimator factor (run 60 takes the CF4 mean)'] = fmean[name.split('estimator_')[1]][1] / fmean[name.split('estimator_')[1]][0]
            out['conventions'][name][g] = stats([vals[k] for k in keys], c)
    out['row_keys'] = {g: keys for g, keys in groups.items()}
    # the estimator envelope of (a) and (b): min / max of the group means over the same-estimator arms, midpoint +- half range
    env = {}
    for lab, pre in (('a', 'a_same_estimator_'), ('b', 'b_beam_estimator_')):
        env[lab] = {}
        for g in groups:
            ms = {n[len(pre):]: d[g]['mean'] for n, d in out['conventions'].items() if n.startswith(pre)}
            lo, hi = min(ms.values()), max(ms.values())
            env[lab][g] = dict(per_estimator=ms, lo=lo, hi=hi, mid=round((lo + hi) / 2, 3), half_range=round((hi - lo) / 2, 3))
    out['estimator_envelope'] = env
    # the bench reading of the same quantity as (b): w T / g_geom on the bench is k_w,Y * v_bundle * T_bench / 28.6 mm
    out['bench_reading_b'] = {e: dict(T_bench_ns=round(est_bench[e]['T'], 1),
                                      value=round(KW_Y * V_BUNDLE * est_bench[e]['T'] / 1e3 / G_GEOM, 4),
                                      err=round(KW_Y * V_BUNDLE * est_bench[e]['T'] / 1e3 / G_GEOM
                                                * np.hypot(gerr, est_bench[e]['T_err'] / est_bench[e]['T']), 4))
                              for e in est_bench}
    # one line per convention and group: value +- uncertainty (stat = error of the mean, correlated terms in quadrature;
    # for (a) and (b) the estimator envelope is added as half its range)
    summ = {}
    for g in groups:
        summ[g] = {}
        for n in ('c_as_now', 'c_as_now_g28.6', 'b_no_bench_factor', 'a_audit_Tinput', 'a_same_estimator_xwidth'):
            q = out['conventions'][n][g]
            summ[g][n] = dict(value=q['mean'], uncertainty=q['err_total'], rms=q['rms'], err_mean=q['err_mean'])
        for lab, rep in (('a', 'a_same_estimator_xwidth'), ('b', 'b_no_bench_factor')):
            e = env[lab][g]; base = out['conventions'][rep][g]['err_total']
            summ[g][f'{lab}_with_estimator_envelope'] = dict(value=e['mid'], uncertainty=round(float(np.hypot(e['half_range'], base)), 3),
                                                             range=[e['lo'], e['hi']])
    out['summary'] = summ
    out['toy'] = 'results_t_toy.json (t_toy.py): uniform-charge estimators (x_width, flat) read 1-8 % short for a column that ' \
                 'loses 37-70 % of its charge; the gradient box reads 0.5-4 % long'
    out['placeholder_WS4'] = 'CF4 rows refitted with the Magboltz D_p: pending (WS4). The D_p moves w, so it scales every ' \
                             'convention of the CF4 group by the same factor.'
    return out


def main():
    W4 = json.load(open(WS4))['rows']
    S = {k: r['s_y'] for k, r in W4.items()}
    new, old = compute(S), compute(None)
    new['Dp'] = ('Magboltz D_p of each setting (WS4, papers/paper2/update_2026-12-21/ws4_cf4_dp/results/results.json): '
                 'every convention times s_y per setting')
    new['s_y'] = {k: round(v, 5) for k, v in S.items()}
    new['inputs']['ws4'] = os.path.relpath(WS4, REPO)
    new['bench_Dp'] = {k: old[k] for k in ('conventions', 'estimator_envelope', 'summary')}
    new['bench_Dp']['Dp'] = 'the pass: chamber E bench D_p = 0.020 (values before WS4)'
    new.pop('placeholder_WS4', None)
    out = new
    json.dump(out, open(os.path.join(HERE, 'results.json'), 'w'), indent=1)
    for name, d in out['conventions'].items():
        print(f'{name:34s}', '  '.join(f"{g.split(' (')[0]}: {q['mean']:.3f} rms {q['rms']:.3f} eom {q['err_mean']:.3f} tot {q['err_total']:.3f}"
                                     for g, q in d.items() if g != 'how'))
    print(json.dumps(out['estimator_factors'], indent=1))


if __name__ == '__main__':
    main()
