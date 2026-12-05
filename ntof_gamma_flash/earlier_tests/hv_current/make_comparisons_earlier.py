#!/usr/bin/env python3
"""make_comparisons_earlier.py -- the controlled comparisons of the flash charge per 1e12 protons (matched-filter
HV-current estimate) in the February and May 2026 tests.  Each comparison is made at matched gas and resist HV with a
common-slope fit (compare_earlier.py), and each comes with one or more CONTROLS (the same configuration at two times)
whose rms ln ratio is the gain-drift systematic of that comparison.
Outputs: results/comparisons_earlier.csv, results/controls_earlier.csv, figures/cmp_*.png"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import earlier_lib as L
import compare_earlier as C

a = C.load()
F = dict(camp='feb_beam', det='mx17_1')
D3 = dict(camp='may_beam', det='mx17_3')
D4 = dict(camp='may_beam', det='mx17_4')
ROWS, CTRL = [], []


def run_cmp(name, spec, title, kind='comparison', v0=None, quad=None, slope=None, note='', gate=True):
    """spec: list of (label, pick-kwargs).  First = reference."""
    groups = [C.pick(a, **kw) for _, kw in spec]
    labels = [l for l, _ in spec]
    n = [len(g) for g in groups]
    if min(n) < 2:
        r = dict(name=name, kind=kind, cfg=labels[1:], ref=labels[0], status=f'too few usable sub-runs {n}', note=note)
        (CTRL if kind == 'control' else ROWS).append(r); print(name, r['status']); return None
    rows, f = C.compare(groups, labels, v0=v0, quad=quad, slope=slope, gate=gate)
    for r in rows:
        r.update(name=name, kind=kind, note=note)
        (CTRL if kind == 'control' else ROWS).append(r)
        if r['status'] != 'ok': print(f"{name:34s} {r['cfg']:>34s} / {r['ref']:<30s} NOT MEASURABLE: {r['status']}"); continue
        print(f"{name:34s} {r['cfg']:>34s} / {r['ref']:<30s} {r['ratio']:7.3f} +- {r['ln_err']:.3f} (ln)  V={r['v_eval']:.0f} "
              f"[{r['overlap']}] n={r['n_pts']} efold={r['efold_V']:.1f} chi2/dof={r['chi2_dof']:.1f}")
    C.plot(groups, labels, f, title + ('' if f is not None else '  [not measurable]'), f'cmp_{name}.png')
    return rows


def main():
    # ------------------------------------------------------------------ controls (gain drift)
    run_cmp('ctl_feb_he6_B4C_88_vs_107_108', [('B4C run_88', dict(**F, runs=[88], drift=1000)), ('B4C run_107,108', dict(**F, runs=[107, 108], drift=1000))],
            'control: He/Eth 6 mm Al frame, B4C, drift 1000 V, Feb 22 vs Feb 24-25', kind='control')
    run_cmp('ctl_feb_he6_Pb_86_vs_87', [('Pb run_86', dict(**F, runs=[86], drift=1000)), ('Pb run_87', dict(**F, runs=[87], drift=1000))],
            'control: He/Eth 6 mm Al, Pb, drift 1000 V, Feb 21 vs 22', kind='control')
    run_cmp('ctl_feb_he6_C_84_vs_85', [('carbon run_84', dict(**F, runs=[84], drift=1000)), ('carbon run_84 drift1500->85', dict(**F, runs=[85], drift=1500))],
            'control-like: He/Eth 6 mm Al, carbon, run_84 (1000 V) vs run_85 (1500 V drift)', kind='control_skip')
    run_cmp('ctl_feb_he6c_B4C_128_vs_130', [('B4C 55cm run_128', dict(**F, runs=[128], drift=1000)), ('B4C 55cm run_129,130', dict(**F, runs=[129, 130], drift=1000))],
            'control: He/Eth 6 mm carbon frame 55 cm, B4C, Feb 28 morning vs noon', kind='control')
    run_cmp('ctl_feb_he11_141_vs_143', [('11 mm run_141', dict(**F, runs=[141], drift=800)), ('11 mm run_143', dict(**F, runs=[143], drift=800))],
            'control: He/Eth 11 mm, carbon, drift 800 V, Mar 1 afternoon vs night', kind='control')
    run_cmp('ctl_feb_co2_30_B4C_64_vs_65_66', [('B4C run_64', dict(**F, runs=[64])), ('B4C run_65,66', dict(**F, runs=[65, 66]))],
            'control: Ar/CO2 30 mm, B4C, Feb 16 vs 17', kind='control')
    run_cmp('ctl_feb_co2_6_Pb_76_vs_77', [('Pb run_76', dict(**F, runs=[76], drift=1000)), ('Pb run_77', dict(**F, runs=[77], drift=1000))],
            'control: Ar/CO2 6 mm Al, Pb, drift 1000 V, Feb 19 vs 20', kind='control')
    run_cmp('ctl_feb_cf4_30_B4C_59_vs_60_61', [('B4C run_59', dict(**F, runs=[59])), ('B4C run_60,61', dict(**F, runs=[60, 61]))],
            'control: Ar/CF4 30 mm, B4C, Feb 13 vs 14-15', kind='control')
    run_cmp('ctl_feb_he30_none_24_26_vs_31_32', [('none run_24-26', dict(**F, runs=[24, 25, 26])), ('none+PE/Pb run_31,32', dict(**F, runs=[31, 32]))],
            'control-ish: He/Eth 30 mm, no target, Feb 4 vs Feb 6 (PE/Pb stack added)', kind='control')
    run_cmp('ctl_may_d3_cf4_C_11_12_vs_19', [('Det-3 run_11,12', dict(**D3, runs=[11, 12])), ('Det-3 run_19', dict(**D3, runs=[19]))],
            'control: May Det-3 Ar/CF4, carbon, May 11-12 vs 13', kind='control')
    run_cmp('ctl_may_d4_cf4_C_19_vs_20_32', [('Det-4 run_19', dict(**D4, runs=[19])), ('Det-4 run_20-34', dict(**D4, runs=list(range(20, 35))))],
            'control: May Det-4 Ar/CF4, carbon, plate on, May 13 night vs day', kind='control')

    # ------------------------------------------------------------------ 1. drift gap
    run_cmp('gap_he_6_vs_11_cframe', [('6 mm run_139 drift 500', dict(**F, runs=[139], drift=500)), ('11 mm run_141,143 drift 800', dict(**F, runs=[141, 143], drift=800))],
            'gap: He/Eth carbon frame, carbon target, 20 cm; 6 mm (833 V/cm) vs 11 mm (727 V/cm)', note='same day; 11 mm gas still flushing air; mesh possibly damaged at the change')
    run_cmp('gap_he_6_vs_11_cframe_lowfield', [('6 mm run_139 drift 250', dict(**F, runs=[139], drift=250)), ('11 mm run_141,143 drift 500', dict(**F, runs=[141, 143], drift=500))],
            'gap: He/Eth carbon frame, carbon target; 6 mm (417 V/cm) vs 11 mm (455 V/cm)')
    run_cmp('gap_he_6_vs_30_Al', [('6 mm run_84,85 drift 500', dict(**F, runs=[84, 85], drift=500)), ('30 mm run_33,34', dict(**F, runs=[33, 34]))],
            'gap: He/Eth Al frame, carbon target; 6 mm (833 V/cm) vs 30 mm (drift 600 V, 200 V/cm)', note='15 days apart; different drift field')
    run_cmp('gap_co2_6_vs_30_B4C', [('6 mm run_69-71 drift 500', dict(**F, runs=[69, 70, 71], drift=500)), ('30 mm run_64-66', dict(**F, runs=[64, 65, 66]))],
            'gap: Ar/CO2 Al frame, B4C; 6 mm (833 V/cm) vs 30 mm (200 V/cm)')
    run_cmp('gap_co2_6_vs_30_empty', [('6 mm run_74 drift 1000', dict(**F, runs=[74, 75], drift=1000)), ('30 mm run_67,68', dict(**F, runs=[67, 68]))],
            'gap: Ar/CO2 Al frame, empty holder; 6 mm (1667 V/cm) vs 30 mm (200 V/cm)')

    # ------------------------------------------------------------------ 2. drift field
    for drift in (0, 500):
        run_cmp(f'field_co2_6_run71_{drift}_vs_1000', [('drift 1000 V', dict(**F, runs=[69, 70, 71], drift=1000)), (f'drift {drift} V', dict(**F, runs=[69, 70, 71], drift=drift, dtol=15))],
                f'drift field: Ar/CO2 6 mm, B4C (runs 69-71); drift {drift} V vs 1000 V')
    for runs, lab in [([84, 85, 86, 87, 88, 89], 'Al frame, runs 84-89'), ([107, 108], 'Al frame B4C runs 107-108'),
                      ([126, 128, 129, 130], 'carbon frame 55 cm, runs 126-130'), ([131, 136, 138, 139], 'carbon frame 20 cm, runs 131-139')]:
        spec = [('drift 1000 V', dict(**F, runs=runs, drift=1000))]
        for dv in (250, 500, 1500):
            if len(C.pick(a, **F, runs=runs, drift=dv, dtol=15)) >= 2: spec.append((f'drift {dv} V', dict(**F, runs=runs, drift=dv, dtol=15)))
        if len(spec) > 1:
            run_cmp(f'field_he6_{runs[0]}_{runs[-1]}', spec, f'drift field: He/Eth 6 mm, {lab}')
    run_cmp('field_he11', [('drift 800 V', dict(**F, runs=[141, 142, 143], drift=800)), ('drift 500 V', dict(**F, runs=[141, 142, 143], drift=500))],
            'drift field: He/Eth 11 mm, carbon (runs 141-143)')
    for det, D in (('Det-3', D3), ('Det-4', D4)):
        spec = [('drift 600 V', dict(**D, runs=[47], drift=600, dtol=15))]
        for dv in (0, 100, 300):
            spec.append((f'drift {dv} V', dict(**D, runs=[47], drift=dv, dtol=15)))
        run_cmp(f'field_may_neiso_{det}', spec, f'drift field: May {det}, Ne/Iso 95/5, run_47 (1-min sub-runs)',
                gate=True)
        run_cmp(f'field_may_cf4_{det}', [('drift 800 V', dict(**D, runs=[12, 19], drift=800, dtol=15, vlo=600, vhi=640)),
                                         ('drift 400 V', dict(**D, runs=[12, 19], drift=400, dtol=15, vlo=600, vhi=640))],
                f'drift field: May {det}, Ar/CF4, runs 12 and 19, 600-640 V', slope=False, gate=False)

    # ------------------------------------------------------------------ 3. frame
    for tgt, al, cf in [('carbon', [84, 85], [139]), ('Pb', [86, 87], [136]), ('empty', [95, 96], [137, 138]), ('B4C', [88, 107, 108], [131, 132, 133, 134, 135])]:
        run_cmp(f'frame_he6_{tgt}', [(f'Al frame {tgt} ' + ','.join(map(str, al)), dict(**F, runs=al, drift=1000)), (f'carbon frame {tgt} ' + ','.join(map(str, cf)), dict(**F, runs=cf, drift=1000))],
                f'frame: He/Eth 6 mm, 20 cm, {tgt} target, drift 1000 V', note='Feb 21-25 vs Feb 28-Mar 1; gas refilled in between')
    run_cmp('frame_co2_6_B4C', [('Al frame B4C run_69-71', dict(**F, runs=[69, 70, 71], drift=1000)), ('carbon frame B4C run_113-118', dict(**F, runs=[113, 114, 115, 116, 117, 118], drift=1000))],
            'frame: Ar/CO2 6 mm, 20 cm, B4C, drift 1000 V', note='carbon-frame gas "probably not totally flushed" (logbook)')

    # ------------------------------------------------------------------ 4. distance
    run_cmp('dist_he6c_B4C', [('B4C 20 cm run_131-135', dict(**F, runs=[131, 132, 133, 134, 135], drift=1000)), ('B4C 55 cm run_128-130', dict(**F, runs=[128, 129, 130], drift=1000))],
            'distance: He/Eth 6 mm carbon frame, B4C, drift 1000 V; 55 cm vs 20 cm', note='nBLMs removed in the same access')
    run_cmp('dist_he6c_Pb', [('Pb 20 cm run_136', dict(**F, runs=[136], drift=1000)), ('Pb 55 cm run_126', dict(**F, runs=[125, 126, 127], drift=1000))],
            'distance: He/Eth 6 mm carbon frame, Pb, drift 1000 V; 55 cm vs 20 cm')
    run_cmp('dist_co2_6c_B4C', [('B4C 20 cm run_113-118', dict(**F, runs=[113, 114, 115, 116, 117, 118], drift=1000)), ('B4C 55 cm run_119-121', dict(**F, runs=[119, 120, 121], drift=1000))],
            'distance: Ar/CO2 6 mm carbon frame, B4C, drift 1000 V; 55 cm vs 20 cm')
    run_cmp('dist_cf4_30_corner', [('no target, cap, 20 cm run_56-58', dict(**F, runs=[56, 57, 58])), ('corner of room run_55', dict(**F, runs=[55]))],
            'distance: Ar/CF4 90/10 30 mm; corner of the room (run_55) vs on beam, no target, cap on (runs 56-58)')
    run_cmp('dist_cf4_30_table', [('carbon 20 cm run_50', dict(**F, runs=[50])), ('horizontal on table run_52-54', dict(**F, runs=[52, 53, 54])), ('corner run_55', dict(**F, runs=[55]))],
            'position: Ar/CF4 90/10 30 mm; on beam (carbon) vs horizontal on table vs corner')
    run_cmp('dist_may_d3_corner', [('Det-3 on beam run_69-71', dict(**D3, runs=[69, 70, 71])), ('Det-3 corner run_72-74', dict(**D3, runs=[72, 73, 74]))],
            'distance: May Det-3 Ar/CF4/Iso; corner (runs 72-74) vs on beam (69-71)')

    # ------------------------------------------------------------------ 5. targets
    he30 = [('none run_24-26', [24, 25, 26]), ('Timepix run_19', [19]), ('none, cap on run_23', [23]), ('Pb run_27,28', [27, 28]),
            ('B4C run_29,30', [29, 30]), ('none+PE/Pb run_31,32', [31, 32]), ('carbon run_33,34', [33, 34])]
    run_cmp('tgt_he30', [(l, dict(**F, runs=r)) for l, r in he30], 'targets: He/Eth 30 mm Al frame, drift 600 V')
    he6 = [('empty run_95,96', [95, 96]), ('carbon run_84,85', [84, 85]), ('Pb run_86,87', [86, 87]), ('B4C run_88-111', list(range(88, 112)))]
    run_cmp('tgt_he6_Al', [(l, dict(**F, runs=r, drift=1000)) for l, r in he6], 'targets: He/Eth 6 mm Al frame, 20 cm, drift 1000 V')
    he6c = [('empty run_137,138', [137, 138]), ('carbon run_139', [139]), ('Pb run_136', [136]), ('B4C run_131-135', [131, 132, 133, 134, 135])]
    run_cmp('tgt_he6_cframe', [(l, dict(**F, runs=r, drift=1000)) for l, r in he6c], 'targets: He/Eth 6 mm carbon frame, 20 cm, drift 1000 V')
    co2_30 = [('empty run_67,68', [67, 68]), ('B4C run_64-66', [64, 65, 66])]
    run_cmp('tgt_co2_30', [(l, dict(**F, runs=r)) for l, r in co2_30], 'targets: Ar/CO2 30 mm Al frame')
    co2_6 = [('empty run_73-75', [73, 74, 75]), ('B4C run_69-71', [69, 70, 71]), ('Pb run_76,77', [76, 77]), ('carbon run_80,81', [80, 81])]
    run_cmp('tgt_co2_6_Al', [(l, dict(**F, runs=r, drift=1000)) for l, r in co2_6], 'targets: Ar/CO2 6 mm Al frame, drift 1000 V')
    cf4 = [('none, cap on run_56-58', [56, 57, 58]), ('carbon run_50', [50]), ('B4C run_59-61', [59, 60, 61])]
    run_cmp('tgt_cf4_30', [(l, dict(**F, runs=r)) for l, r in cf4], 'targets: Ar/CF4 90/10 30 mm Al frame')
    for det, D in (('Det-3', D3), ('Det-4', D4)):
        run_cmp(f'tgt_may_{det}', [('carbon run_19-34', dict(**D, runs=list(range(19, 35)), vlo=630, vhi=640)), ('B4C misaligned run_35-38', dict(**D, runs=list(range(35, 39)), vlo=630, vhi=640))],
                f'targets: May {det}, Ar/CF4 90/10 at 635 V, carbon vs (misaligned) B4C', slope=False, gate=False)

    # ------------------------------------------------------------------ 6. Al plate on Det-4
    W = dict(vlo=600, vhi=640)
    run_cmp('alplate_d4', [('Det-4 no plate run_11-17', dict(**D4, runs=list(range(11, 18)), **W)), ('Det-4 plate run_18-34', dict(**D4, runs=list(range(18, 35)), **W))],
            'Al plate (2 mm) on Det-4: Ar/CF4 90/10, carbon target, 600-640 V', slope=False, gate=False,
            note='window 600-640 V, no slope (Det-4 charge is flat in V here)')
    run_cmp('alplate_d3_control', [('Det-3 run_11-17', dict(**D3, runs=list(range(11, 18)), **W)), ('Det-3 run_18-34', dict(**D3, runs=list(range(18, 35)), **W))],
            'control for the Al plate: Det-3 (no plate) over the same two periods, 600-640 V', slope=False, gate=False)
    run_cmp('ctl_may_d4_cf4_19_32_vs_43_44', [('Det-4 run_19-34', dict(**D4, runs=list(range(19, 35)), **W)), ('Det-4 run_43,44 (B4C misaligned)', dict(**D4, runs=[43, 44], **W))],
            'Det-4 Ar/CF4 600-640 V: carbon (May 13-14) vs misaligned B4C (May 15)', slope=False, gate=False)
    run_cmp('gap_may_d4_vs_d3_cf4', [('Det-3 16 mm run_11-44', dict(**D3, runs=list(range(11, 45)), **W)), ('Det-4 30 mm run_11-44', dict(**D4, runs=list(range(11, 45)), **W))],
            'gap: May Det-4 (30 mm) vs Det-3 (16 mm), Ar/CF4 600-640 V, same sub-runs', slope=False, gate=False,
            note='different chambers, gains and HV filters; Det-4 template catches only the prompt part')
    for gas, runs, w in [('neiso', range(45, 55), dict(vlo=500, vhi=550)), ('heeth', range(55, 62), dict(vlo=505, vhi=550))]:
        run_cmp(f'gap_may_d4_vs_d3_{gas}', [('Det-3 16 mm', dict(**D3, runs=list(runs), **w)), ('Det-4 30 mm', dict(**D4, runs=list(runs), **w))],
                f'gap: May Det-4 vs Det-3, {gas}', slope=False, gate=False)

    pd.DataFrame(ROWS).to_csv(os.path.join(L.RES, 'comparisons_earlier.csv'), index=False)
    pd.DataFrame(CTRL).to_csv(os.path.join(L.RES, 'controls_earlier.csv'), index=False)


if __name__ == '__main__':
    main()
