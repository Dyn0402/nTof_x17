#!/usr/bin/env python3
"""summarize.py [--refit-dir R] [--pass-dir P] [--vbox-dir V] -- WS4 results.json: the 13 known-angle rows of chamber E
with the pass's D_p (0.020, chamber E's bench value) and with the Magboltz D_p of their gas (gas_dp.json).

What moves.  D_p enters only the fit of each plane, so only the fitted slope w moves.  The column velocity
(v_col = 28.8 mm / T, T the box-fit duration of the stacked strip sum, rerun/sps_followup/vbox.py) is a property of the
data and does not depend on D_p.  The known-angle ratio of tan_known.py is
    ratio = |tan_y_column| / tan 25.4 deg,  tan_y_column = tan_y(pass) * v_fit / v_col,  tan_y(pass) = 1e3 w / (k_w v_fit),
so it moves by the same factor s as w.  s is measured on a subsample (the first 300 planes per view that pass the pass's
own cuts, cf4_dp_refit.py), each plane refitted at both D_p values: s = median w(gas) / median w(0.020) over the same
planes, signed like the pass's median tan (the per-plane median ratio and the ratio of median |w| are given as checks), with a bootstrap error over planes.  The new ratio is the pass
ratio (all planes) times s.

Per setting the file gives, old and new, everything needed to redo the conversion in another convention (WS3): the
median |w| of the inclined view, k_w, v_fit, the column durations T_box (x, y) and v_col, the gap of v_col (28.8 mm),
tan_y with k_w (as now) and without k_w (pure w / v_col), and the ratio.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
WD = os.path.join(os.environ.get('WORK_DATA', '/media/ucla/work'), 'paper2_update', 'ws4')
TAN_STAGE = float(np.tan(np.radians(25.4)))
GAP_VCOL_MM = 28.8
DP_PASS = 0.020
T_BEAM_BACK_OV07 = 91170.0
CF4 = ['run62_rot25_ladder__d600', 'run62_rot25_ladder__d700', 'run63_rot25__d575', 'run63_rot25__d625', 'run63_rot25__d675']
RUN60 = ['run60_flush__ov01', 'run60_flush__ov07', 'run60_flush__ov08', 'run60_flush__ov09', 'run60_flush__ov11',
         'run60_flush__ov12', 'run60_flush__ov13', 'run60_flush__ov14']


def boot_ratio(a, b, n=2000, seed=1):
    """median(a) / median(b) over paired planes (signed, as the pass's median tan: about 8 % of the inclined planes
    fit with the opposite sign), and its bootstrap rms"""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    s = np.median(a) / np.median(b)
    idx = rng.integers(0, len(a), (n, len(a)))
    bs = np.median(a[idx], axis=1) / np.median(b[idx], axis=1)
    return float(s), float(np.std(bs))


def group(vals):
    v = np.asarray(vals, float)
    return dict(n=int(len(v)), mean=float(v.mean()), rms=float(v.std()), sd=float(v.std(ddof=1)),
                err_of_mean=float(v.std(ddof=1) / np.sqrt(len(v))), min=float(v.min()), max=float(v.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refit-dir', default=os.path.join(HERE, 'results', 'refit'))
    ap.add_argument('--pass-dir', default=os.path.join(WD, 'pass'))
    ap.add_argument('--vbox-dir', default=os.path.join(WD, 'vbox'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'results.json'))
    a = ap.parse_args()
    KA = json.load(open(os.path.join(REPO, 'rerun', 'paper1_spsfigs', 'results', 'known_angle.json')))['rows']
    GD = json.load(open(os.path.join(HERE, 'results', 'gas_dp.json')))
    kw = json.load(open(os.path.join(WD, 'bundle', 'calib_bundle', 'bundle.json')))['kw']
    VB = {r['key']: r for r in csv.DictReader(open(os.path.join(REPO, 'rerun', 'sps_followup', 'results', 'v_no_v_rows.csv')))}
    for p in glob.glob(os.path.join(a.vbox_dir, '*', 'vbox.json')):
        for k, r in json.load(open(p)).items():
            VB[k] = dict(T_box_x=r['x']['T_box'], T_box_y=r['y']['T_box'], src='vbox.json (EOS paper1_spsfigs/vbox)')
    rows, lin = {}, {}
    for key in CF4 + RUN60:
        ka, gd = KA[key], GD['rows'][key]
        T = pd.read_parquet(os.path.join(a.pass_dir, key, 'events.parquet'))
        o = dict(group='pure CF4' if key in CF4 else 'run60 transition', gas=ka['gas'], field_Vcm=ka['field_Vcm'],
                 stage_deg=ka['stage_deg'], Dp_old=DP_PASS, Dp_new=gd['Dp'], Dp_source=gd['group'],
                 DT_um_rtcm=gd['DT_um_rtcm'], v_row_for_Dp_um_ns=gd['v_row_um_ns'])
        if 'cf4_fraction' in gd:
            o.update(cf4_fraction=gd['cf4_fraction'], Dp_co2_end=gd['Dp_co2_end'], Dp_cf4_end=gd['Dp_cf4_end'])
        # the pass (all planes with the pass cuts): w, tan
        for v in 'xy':
            m = T[f'{v}_ok'].astype(bool) & T[f'{v}_quality_ok'].astype(bool)
            if key == 'run60_flush__ov07':
                m &= T.t_wall >= T_BEAM_BACK_OV07
            o[f'n_pass_{v}'] = int(m.sum())
            o[f'w_{v}_old_um_ns'] = abs(float(np.median(T[f'{v}_w'][m]))) * 1e3      # |median of the signed w|
            o[f'tan_{v}_fit_old'] = float(np.median(T[f'{v}_tan_theta'][m]))
        assert abs(abs(o['tan_y_fit_old']) - abs(ka['tan_y'])) < 1e-9, key
        o.update(kw_x=kw['x'], kw_y=kw['y'], v_fit_um_ns=ka['v_fit'], v_col_um_ns=ka['v_col'], v_col_gap_mm=GAP_VCOL_MM)
        vb = VB[key]
        o.update(T_box_x_ns=float(vb['T_box_x']), T_box_y_ns=float(vb['T_box_y']),
                 T_box_mean_ns=0.5 * (float(vb['T_box_x']) + float(vb['T_box_y'])),
                 vbox_source=vb.get('src', 'rerun/sps_followup/results/v_no_v_rows.csv'))
        assert abs(GAP_VCOL_MM * 1e3 / o['T_box_mean_ns'] - o['v_col_um_ns']) < 0.01, (key, o['T_box_mean_ns'], o['v_col_um_ns'])
        o['tan_y_column_old'] = abs(ka['tan_y_column'])
        o['ratio_old'] = o['tan_y_column_old'] / TAN_STAGE
        o['tan_y_pure_old'] = o['w_y_old_um_ns'] / o['v_col_um_ns']             # no k_w (convention b of the audit)
        assert abs(o['tan_y_pure_old'] - o['tan_y_column_old'] * kw['y']) < 1e-6, key
        # the refit
        F = pd.read_parquet(os.path.join(a.refit_dir, f'{key}.parquet'))
        dpn = float(F.Dp[np.isclose(F.Dp, round(gd['Dp'], 5))].iloc[0])
        o['Dp_new_used'] = dpn
        for v in 'xy':
            g = F[F.view == v]
            pv = g.pivot(index='event_id', columns='Dp', values='w')
            pc = g.pivot(index='event_id', columns='Dp', values='chi2')
            ok = pv[[DP_PASS, dpn]].notna().all(axis=1) & pc[[DP_PASS, dpn]].notna().all(axis=1)
            pv, pc = pv[ok], pc[ok]
            o[f'n_refit_{v}'] = int(ok.sum())
            o[f'n_refit_failed_{v}'] = int((~ok).sum())
            rep = g[g.Dp == DP_PASS]
            o[f'reproduces_pass_{v}'] = float(np.nanmax(np.abs(rep.w / rep.w_pass - 1)))
            s, es = boot_ratio(pv[dpn], pv[DP_PASS])
            o[f's_{v}'] = s
            o[f's_{v}_err'] = es
            o[f's_{v}_per_plane_median'] = float(np.median(pv[dpn] / pv[DP_PASS]))
            o[f's_{v}_abs_medians'] = float(np.median(np.abs(pv[dpn])) / np.median(np.abs(pv[DP_PASS])))
            d = pc[dpn] - pc[DP_PASS]
            o[f'chi2_frac_prefer_new_{v}'] = float(np.mean(d < 0))
            o[f'chi2_median_rel_change_{v}'] = float(np.median(d / pc[DP_PASS]))
            o[f'chi2_sum_rel_change_{v}'] = float(d.sum() / pc[DP_PASS].sum())
            if len([c for c in pv.columns]) > 2:
                lin.setdefault(key, {})[v] = {f'{c:.4f}': float(np.median(pv[c]) / np.median(pv[DP_PASS]))
                                              for c in pv.columns}
        s = o['s_y']
        o.update(w_y_new_um_ns=o['w_y_old_um_ns'] * s, w_x_new_um_ns=o['w_x_old_um_ns'] * o['s_x'],
                 tan_y_fit_new=o['tan_y_fit_old'] * s, tan_y_column_new=o['tan_y_column_old'] * s,
                 tan_y_pure_new=o['tan_y_pure_old'] * s, ratio_new=o['ratio_old'] * s,
                 ratio_shift=o['ratio_old'] * (s - 1))
        rows[key] = o
        print(f"{key:26s} Dp {DP_PASS:.3f}->{dpn:.5f}  s_y {s:.4f}±{o['s_y_err']:.4f} (pp {o['s_y_per_plane_median']:.4f})  "
              f"s_x {o['s_x']:.3f}  ratio {o['ratio_old']:.4f}->{o['ratio_new']:.4f}  prefer new X {o['chi2_frac_prefer_new_x']:.2f} "
              f"Y {o['chi2_frac_prefer_new_y']:.2f}  sum dchi2 Y {o['chi2_sum_rel_change_y']:+.3f}")
    groups = {}
    for name, keys in (('pure CF4 (5)', CF4), ('run60 transition (8)', RUN60), ('all 13', CF4 + RUN60)):
        groups[name] = dict(ratio_old=group([rows[k]['ratio_old'] for k in keys]),
                            ratio_new=group([rows[k]['ratio_new'] for k in keys]),
                            slope_factor_y=group([rows[k]['s_y'] for k in keys]),
                            ratio_pure_old=group([rows[k]['tan_y_pure_old'] / TAN_STAGE for k in keys]),
                            ratio_pure_new=group([rows[k]['tan_y_pure_new'] / TAN_STAGE for k in keys]))
        g = groups[name]
        print(f"{name:22s} ratio {g['ratio_old']['mean']:.4f} ± {g['ratio_old']['rms']:.4f} -> {g['ratio_new']['mean']:.4f} ± "
              f"{g['ratio_new']['rms']:.4f} (err of mean {g['ratio_new']['err_of_mean']:.4f}); slope x{g['slope_factor_y']['mean']:.4f} "
              f"({g['slope_factor_y']['min']:.4f}-{g['slope_factor_y']['max']:.4f})")
    out = dict(
        what='WS4 (Paper II update 2026-12-21, D4): the 13 known-angle rows of chamber E refitted with the Magboltz D_p',
        convention_now='ratio = |tan_y_column| / tan 25.4 deg; tan_y_column = 1e3 w_y / (k_w_y v_col); v_col = 28.8 mm / T_box_mean '
                       '(tan_known.py); old = pass (D_p 0.020), new = old x s_y',
        sources=dict(pass_tables='EOS cosmic_bench/Analysis_pass1/sps/<key>/events.parquet (code 3ac0e79), local copy ' + a.pass_dir,
                     known_angle='rerun/paper1_spsfigs/results/known_angle.json',
                     vbox='rerun/sps_followup/results/v_no_v_rows.csv (run60) and EOS x17rerun/paper1_spsfigs/vbox/<key>/vbox.json (CF4)',
                     gas_dp='results/gas_dp.json (gas_dp_cf4.py)', refit='cf4_dp_refit.py -> ' + a.refit_dir,
                     bundle='Analysis_pass1/mx17_det4_day_6-24-26/long_run/mx17_4/wft/calib_bundle (k_w, D_p 0.020)'),
        tan_stage=TAN_STAGE, groups=groups, slope_vs_Dp=lin, rows=rows)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
