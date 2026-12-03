rng = lambda *x: list(range(*x))
COMPS = {}
COMPS['a_target_vs_none_95_5'] = dict(
    title='(a) no target vs 3He capsule, Ar/iso 95/5, drift 800 V',
    cfgs={'no target (run_14-24)': rng(14, 25), '3He (run_43-45)': [43, 44, 45]}, drift=800)
COMPS['a2_target_vs_none_late3He'] = dict(
    title='(a2) no target vs 3He incl. run_50/51 (later, scint trigger), 95/5, drift 800 V',
    cfgs={'no target (run_14-24)': rng(14, 25), '3He (run_43-45,50,51)': [43, 44, 45, 50, 51]}, drift=800)
COMPS['b_pb_filter'] = dict(
    title='(b) 20 mm Pb in the beam line: out (run_44,45) vs in (run_46-49), 3He, 95/5, drift 800 V',
    cfgs={'Pb out (run_44,45)': [44, 45], 'Pb in (run_46-49)': [46, 47, 48, 49], 'Pb out later (run_50,51)': [50, 51]}, drift=800)
COMPS['c_b4c_vs_3he'] = dict(
    title='(c) B4C 2.5 mm (run_38-40) vs 3He (run_41,42), Ar/iso 90/10, drift 800 V',
    cfgs={'3He (run_41,42)': [41, 42], 'B4C 2.5mm (run_38-40)': [38, 39, 40], 'Marex (run_32-37)': rng(32, 38)}, drift=800)
COMPS['d_lead_removal'] = dict(
    title='(d) shielding lead removed: before (run_130,132) vs after (run_139), production point, drift 700 V',
    cfgs={'lead (run_130,132)': [130, 132], 'lead removed (run_139)': [139]}, drift=700)
COMPS['d2_lead_removal_wide'] = dict(
    title='(d2) lead removal, all production runs before (118-132) and after (139-162), drift 700 V',
    cfgs={'before (run_118-132)': [r for r in rng(118, 133)], 'after (run_139-162)': rng(139, 163)}, drift=700)
COMPS['e1_marex_vs_none'] = dict(
    title='(e1) Marex target on strings (run_25-27) vs no target (run_19-24), Ar/iso 95/5, drift 800 V',
    cfgs={'no target (run_19-24)': rng(19, 25), 'Marex (run_25-27)': [25, 26, 27]}, drift=800)
COMPS['e2_gas_3he'] = dict(
    title='(e2) 3He capsule: gas 95/5 (run_43-45) vs 90/10 (run_41,42): the gas-gain effect, drift 800 V',
    cfgs={'3He 90/10 (run_41,42)': [41, 42], '3He 95/5 (run_43-45)': [43, 44, 45]}, drift=800)

# controls: same configuration, different time -> the scatter that is gain drift
CTRL = {
 'ctl_95_5_none_early_late': dict(title='control: no target, 95/5, run_19 (Jul 10 morning) vs run_23,24 (Jul 10 evening)',
        cfgs={'run_19': [19], 'run_23,24': [23, 24]}, drift=800),
 'ctl_95_5_3He_44_vs_45': dict(title='control: 3He 95/5, run_44 vs run_45 (2 h apart)',
        cfgs={'run_44': [44], 'run_45': [45]}, drift=800),
 'ctl_95_5_Pbin_46_47_vs_48_49': dict(title='control: Pb in, run_46,47 vs run_48,49 (Jul 16 eve vs night)',
        cfgs={'run_46,47': [46, 47], 'run_48,49': [48, 49]}, drift=800),
 'ctl_90_10_3He_41_vs_42': dict(title='control: 3He 90/10, run_41 vs run_42 (Jul 15)',
        cfgs={'run_41': [41], 'run_42': [42]}, drift=800),
 'ctl_90_10_marex_32_33_vs_34_37': dict(title='control: Marex 90/10, run_32,33 vs run_34-37 (Jul 12-14)',
        cfgs={'run_32,33': [32, 33], 'run_34-37': rng(34, 38)}, drift=800),
 'ctl_90_10_B4C_38_vs_39_40': dict(title='control: B4C, run_38 (flash scan) vs run_39,40 (scint)',
        cfgs={'run_38': [38], 'run_39,40': [39, 40]}, drift=800),
 'ctl_prod_before_130_vs_132': dict(title='control: production, run_130 vs run_132',
        cfgs={'run_130': [130], 'run_132': [132]}, drift=700),
 'ctl_prod_runs_100_to_112': dict(title='control: production, run_100-108 vs run_110-118',
        cfgs={'run_100-108': rng(100, 109), 'run_110-118': rng(110, 119)}, drift=700),
}

