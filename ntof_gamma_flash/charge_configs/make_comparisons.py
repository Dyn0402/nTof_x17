#!/usr/bin/env python3
"""make_comparisons.py -- configuration comparisons (a)-(e), controls, campaign timeline.  Reads
results/flash_charge_all_subruns.csv (reduce_all.py).  Writes results/*.csv, results/summary.json and figures to
/media/ucla/work/nTof_x17/gamma_flash/out/charge_configs/."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_lib as L
import matplotlib.pyplot as plt

R = os.path.join(L.HERE, 'results')
a = L.load()
rng = lambda *x: list(range(*x))

# ---------------------------------------------------------------- configurations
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

def cfg_meta(cfgs):
    rows = []
    for l, rr in cfgs.items():
        s = a[a.run.isin([f'run_{r}' for r in rr])]
        u = s[s.usable]
        rows.append(dict(cfg=l, runs=f'{min(rr)}-{max(rr)}', first=s.date.min()[:16], last=s.date.max()[:16],
                         gas='/'.join(sorted(set(s.gas))), target='/'.join(sorted(set(s.target))),
                         beam_filter='/'.join(sorted(set(s.beam_filter))),
                         drift_median=float(u.drift_v.median()) if len(u) else np.nan,
                         trig='/'.join(sorted(set(s.trigger_mode))), n_subruns=int(s.subrun.nunique() * 1),
                         n_usable={d: int((u.det == d).sum()) for d in 'ABCD'},
                         mean_Mp_per_pulse=float(u.mean_e10_per_pulse.mean() / 100) if len(u) else np.nan))
    return pd.DataFrame(rows)

def run_group(table, key, spec, per='p', sys_ln=0.0):
    t, d = L.compare(a, key, spec['cfgs'], drift=spec.get('drift'), per=per)
    t['per'] = per
    return t, d

allrat, allcomb, metas = [], [], []
data = {}
for key, spec in {**COMPS, **CTRL}.items():
    for per in ('p', 'pulse'):
        t, d = run_group(None, key, spec, per)
        allrat.append(t)
        if per == 'p':
            data[key] = d
            L.plot(key, d, spec['cfgs'], spec['title'], f'{key}.png')
            m = cfg_meta(spec['cfgs']); m['comparison'] = key; metas.append(m)
rat = pd.concat(allrat, ignore_index=True)
meta = pd.concat(metas, ignore_index=True)

# ---------------------------------------------------------------- systematic from controls (per gas family)
ctl = rat[rat.comparison.str.startswith('ctl_') & (rat.per == 'p')].dropna(subset=['ln_ratio'])
ctl.to_csv(os.path.join(R, 'controls_ratios.csv'), index=False)
SETS = {   # which control comparisons set the gain-drift systematic of which comparison
    'hours 95/5': ['ctl_95_5_3He_44_vs_45', 'ctl_95_5_Pbin_46_47_vs_48_49'],
    'same evening 95/5 (none)': ['ctl_95_5_none_early_late'],
    'hours 90/10 (3He, B4C)': ['ctl_90_10_3He_41_vs_42', 'ctl_90_10_B4C_38_vs_39_40'],
    'gas settling day 90/10 (Marex)': ['ctl_90_10_marex_32_33_vs_34_37'],
    'production Aug': ['ctl_prod_before_130_vs_132', 'ctl_prod_runs_100_to_112'],
}
sysg = {}
for f, ks in SETS.items():
    g = ctl[ctl.comparison.isin(ks)]
    v = np.mean(g.ln_ratio ** 2 - g.ln_err ** 2)
    sysg[f] = dict(rms_ln=float(np.sqrt(np.mean(g.ln_ratio ** 2))), excess_ln=float(np.sqrt(max(v, 0))), n=int(len(g)), controls=ks,
                   ratios=[round(float(x), 3) for x in g.ratio])
print('controls', json.dumps(sysg, indent=1))
SYS = {'a': 'gas settling day 90/10 (Marex)', 'a2': 'gas settling day 90/10 (Marex)', 'e2': 'gas settling day 90/10 (Marex)',
       'b': 'hours 95/5', 'c': 'hours 90/10 (3He, B4C)', 'd': 'production Aug', 'd2': 'production Aug', 'e1': 'same evening 95/5 (none)'}
sysmap = lambda k: sysg[SYS[k.split('_')[0]]]['rms_ln']

comb = []
for key in COMPS:
    t = rat[(rat.comparison == key) & (rat.per == 'p')]
    c = L.combine(t, sys_ln=sysmap(key)); c['comparison'] = key; comb.append(c)
    t2 = rat[(rat.comparison == key) & (rat.per == 'pulse')]
    c2 = L.combine(t2, sys_ln=sysmap(key)); c2['comparison'] = key + ' [per pulse]'; comb.append(c2)
comb = pd.concat(comb, ignore_index=True)
rat.to_csv(os.path.join(R, 'comparison_ratios_per_chamber.csv'), index=False)
comb.to_csv(os.path.join(R, 'comparison_ratios_combined.csv'), index=False)
meta.to_csv(os.path.join(R, 'comparison_config_matching.csv'), index=False)
json.dump(dict(controls_systematic=sysg, systematic_used={k: SYS[k.split('_')[0]] for k in COMPS}), open(os.path.join(R, 'summary.json'), 'w'), indent=1)

# ---------------------------------------------------------------- ratio overview figure
keys = list(COMPS)
fig, ax = plt.subplots(figsize=(10, 4.6))
lab = []; y = 0
for key in keys:
    t = rat[(rat.comparison == key) & (rat.per == 'p')].dropna(subset=['ln_ratio'])
    for cfg, g in t.groupby('cfg'):
        y += 1; lab.append(f'{key.split("_")[0]}: {cfg} / {g.ref.iloc[0]}')
        for k, (_, r) in enumerate(g.iterrows()):
            ax.errorbar(r.ratio, y + (k - 1.5) * 0.12, xerr=r.ratio * r.ln_err, fmt='o', ms=4, color='CBDA'[0] if False else ['#1f4e79', '#c0504d', '#2e8b57', '#b8860b'][ 'ABCD'.index(r.det)], capsize=2, lw=1)
        c = comb[(comb.comparison == key) & (comb.cfg == cfg)]
        if len(c): ax.axvspan(c.ratio_lo.iloc[0], c.ratio_hi.iloc[0], y - .4, y + .4, color='k', alpha=.08) if False else ax.plot([c.ratio_lo.iloc[0], c.ratio_hi.iloc[0]], [y - .35] * 2, 'k-', lw=3)
ax.axvline(1, color='k', lw=.8, ls=':'); ax.set_xscale('log'); ax.set_yticks(range(1, y + 1)); ax.set_yticklabels(lab, fontsize=6.5)
ax.set_xlabel('charge ratio at fixed resist HV (colours A blue, B red, C green, D gold; black bar = combined +- total)')
ax.invert_yaxis(); ax.grid(alpha=.3, which='both'); fig.tight_layout()
fig.savefig(os.path.join(L.FIG, 'ratios_overview.png'), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- mesh injection on/off (paired)
import re
def paired_mesh(run, pat, key_fn):
    s = a[(a.run == run) & a.usable].copy()
    s['onoff'] = s.subrun.str.extract(pat)[0]
    s = s.dropna(subset=['onoff'])
    s['key'] = s.subrun.map(key_fn)
    rows = []
    for (det, k), g in s.groupby(['det', 'key']):
        for blk, gg in g.groupby('block') if 'block' in g else [('', g)]:
            on, off = gg[gg.onoff == 'On'], gg[gg.onoff == 'Off']
            if len(on) and len(off):
                rows.append(dict(run=run, det=det, key=k, block=blk, v=float(gg.resist_v.mean()),
                                 q_on=float(on.y.mean()) if 'y' in on else float(on.q_per_1e12p_nc.mean()),
                                 q_off=float(off.q_per_1e12p_nc.mean()), ln_ratio=float(np.log(on.q_per_1e12p_nc.mean() / off.q_per_1e12p_nc.mean())),
                                 t_on=on.t.min(), t_off=off.t.min()))
    return pd.DataFrame(rows)

# run_71: acmeshOn/Off_dr{700,600}_ri{0-3}_{seq}: On(seq n) is followed by Off(seq n+1): pair them
s71 = a[(a.run == 'run_71') & a.usable].copy()
m = s71.subrun.str.extract(r'acmesh(On|Off)_dr(\d+)_ri(\d)_(\d+)')
s71['onoff'], s71['dr'], s71['ri'], s71['seq'] = m[0], m[1], m[2], m[3].astype(float)
s71 = s71.dropna(subset=['onoff'])
s71['pair'] = np.where(s71.onoff == 'On', s71.seq, s71.seq - 1)
rows = []
for (det, dr, ri, pr), g in s71.groupby(['det', 'dr', 'ri', 'pair']):
    on, off = g[g.onoff == 'On'], g[g.onoff == 'Off']
    if len(on) == 1 and len(off) == 1:
        rows.append(dict(det=det, dr=dr, ri=ri, pair=pr, v=float(g.resist_v.mean()), ln_ratio=float(np.log(on.q_per_1e12p_nc.iloc[0] / off.q_per_1e12p_nc.iloc[0])),
                         err=float(np.hypot(on.q_per_1e12p_err_nc.iloc[0] / on.q_per_1e12p_nc.iloc[0], off.q_per_1e12p_err_nc.iloc[0] / off.q_per_1e12p_nc.iloc[0]))))
p71 = pd.DataFrame(rows)
p71.to_csv(os.path.join(R, 'mesh_run71_pairs.csv'), index=False)
# run_32: blocks flash/rand/scint x On/Off, V index in the name
s32 = a[(a.run == 'run_32') & a.usable].copy()
m = s32.subrun.str.extract(r'(flash|rand|scint)(On|Off)_A(\d+)_(\d+)')
s32['block'], s32['onoff'], s32['vi'] = m[0], m[1], m[2]
s32 = s32.dropna(subset=['onoff'])
rows = []
for (det, blk, vi), g in s32.groupby(['det', 'block', 'vi']):
    on, off = g[g.onoff == 'On'], g[g.onoff == 'Off']
    if len(on) == 1 and len(off) == 1:
        rows.append(dict(det=det, block=blk, vi=vi, v=float(g.resist_v.mean()), ln_ratio=float(np.log(on.q_per_1e12p_nc.iloc[0] / off.q_per_1e12p_nc.iloc[0])),
                         err=float(np.hypot(on.q_per_1e12p_err_nc.iloc[0] / on.q_per_1e12p_nc.iloc[0], off.q_per_1e12p_err_nc.iloc[0] / off.q_per_1e12p_nc.iloc[0])),
                         t_on=on.t.iloc[0], t_off=off.t.iloc[0]))
p32 = pd.DataFrame(rows)
p32.to_csv(os.path.join(R, 'mesh_run32_pairs.csv'), index=False)

def summ_pairs(p, by):
    out = []
    for k, g in p.groupby(by):
        x = g.ln_ratio.values
        if len(x) < 2: continue
        w = 1 / np.maximum(g.err.values, 0.02) ** 2
        m = np.sum(w * x) / np.sum(w)
        e = max(np.std(x, ddof=1) / np.sqrt(len(x)), 1 / np.sqrt(np.sum(w)))
        out.append(dict(zip(by if isinstance(by, list) else [by], k if isinstance(k, tuple) else [k]), n_pairs=len(x), ratio_on_over_off=np.exp(m), ln_err=e,
                        median_ratio=np.exp(np.median(x))))
    return pd.DataFrame(out)
s71sum = summ_pairs(p71, ['det']); s71sum.to_csv(os.path.join(R, 'mesh_run71_summary.csv'), index=False)
s32sum = summ_pairs(p32, ['det', 'block']); s32sum.to_csv(os.path.join(R, 'mesh_run32_summary.csv'), index=False)
print(s71sum.round(3).to_string()); print(s32sum.round(3).to_string())

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for det, col in zip('ABCD', ['#1f4e79', '#c0504d', '#2e8b57', '#b8860b']):
    g = p71[p71.det == det]; axs[0].errorbar(g.v + 0.3 * 'ABCD'.index(det), np.exp(g.ln_ratio), np.exp(g.ln_ratio) * g.err, fmt='o', ms=3, color=col, label=det, alpha=.7)
    g = p32[p32.det == det]; axs[1].errorbar(g.v + 0.6 * 'ABCD'.index(det), np.exp(g.ln_ratio), np.exp(g.ln_ratio) * g.err, fmt='o', ms=3, color=col, label=det, alpha=.7)
for ax, t in zip(axs, ['run_71 (mesh circuit on A and C only), On/Off pairs 15 min apart', 'run_32 flash/rand/scint blocks, On/Off at the same V']):
    ax.axhline(1, color='k', lw=.8); ax.set_title(t, fontsize=9); ax.set_xlabel('resist HV [V]'); ax.set_ylabel('Q(mesh On) / Q(mesh Off)'); ax.legend(fontsize=7); ax.set_yscale('log'); ax.grid(alpha=.3, which='both')
fig.tight_layout(); fig.savefig(os.path.join(L.FIG, 'e3_mesh_injection.png'), dpi=130); plt.close(fig)

# ---------------------------------------------------------------- drift-field dependence (run_58,61,64 + 60)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
rows = []
for ax, det in zip(axs, 'ABCD'):
    s = a[a.run.isin(['run_58', 'run_60', 'run_61', 'run_62', 'run_63', 'run_64']) & (a.det == det) & a.usable & (a.resist_v > 530) & (a.resist_v < 580)].copy()
    s['dr'] = s.drift_v.round(-1)
    s = s[s.dr.isin(range(200, 800, 50)) | s.dr.isin([200, 300, 400, 500, 600, 700])]
    s = s.assign(y=s.q_per_1e12p_nc, ey=s.q_per_1e12p_err_nc)
    drs = sorted(s.dr.unique())
    gs = [s[s.dr == d] for d in drs]
    ok = [(d, g) for d, g in zip(drs, gs) if len(g) >= 3]
    if len(ok) < 3: continue
    f = L.fit_common([g for _, g in ok], 550.0)
    if f is None: continue
    ref = [i for i, (d, _) in enumerate(ok) if d == 700]; ref = ref[0] if ref else len(ok) - 1
    for i, (d, g) in enumerate(ok):
        dl, e = L.ratio_at(f, i, ref, 550.0)
        rows.append(dict(det=det, drift_v=d, ratio_to_ref=np.exp(dl), ln_err=e, ref_drift=ok[ref][0], n=len(g), slope_per_V=f['slope']))
    ax.errorbar([d for d, _ in ok], [np.exp(L.ratio_at(f, i, ref, 550.0)[0]) for i in range(len(ok))], [np.exp(L.ratio_at(f, i, ref, 550.0)[0]) * L.ratio_at(f, i, ref, 550.0)[1] for i in range(len(ok))], fmt='o-')
    ax.set_title(f'chamber {det}: Q(drift)/Q({ok[ref][0]:.0f} V) at fixed resist HV', fontsize=9); ax.set_xlabel('drift HV [V]'); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(L.FIG, 'e4_drift_field.png'), dpi=130); plt.close(fig)
pd.DataFrame(rows).to_csv(os.path.join(R, 'drift_field_dependence.csv'), index=False)

# ---------------------------------------------------------------- timeline: production reference point
nom = {'A': 540, 'B': 540, 'C': 525, 'D': 520}
p = a[(a.n >= 69) & ((a.drift_v - 700).abs() < 6) & a.usable].copy()
p = p[p.apply(lambda r: abs(r.resist_v - nom[r.det]) < 1.1, axis=1)]
p = p[(p.pulse_rate_hz > 0.05)]
p.to_csv(os.path.join(R, 'timeline_production_subruns.csv'), index=False)
runm = p.groupby(['det', 'run']).agg(t=('t', 'median'), n=('subrun', 'size'), q=('q_per_1e12p_nc', 'median'), q_pulse=('q_use_nc', 'median'),
                                     sub_scatter=('q_per_1e12p_nc', lambda x: float(np.std(np.log(x), ddof=1)) if len(x) > 2 else np.nan),
                                     lead=('lead_shield', 'first'), leak=('leak_ua', 'median')).reset_index()
runm = runm.sort_values(['det', 't']); runm.to_csv(os.path.join(R, 'timeline_production_runs.csv'), index=False)
fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
tl = []
for ax, det in zip(axs, 'ABCD'):
    g = p[p.det == det]; r = runm[runm.det == det]
    ax.errorbar(g.t, g.q_per_1e12p_nc, g.q_per_1e12p_err_nc, fmt='.', ms=3, color='#9ab', lw=.6, alpha=.7, label='sub-runs')
    ax.plot(r.t, r.q, 'o-', color='#1f4e79', ms=4, lw=.8, label='run median')
    ax.axvline(pd.Timestamp('2026-08-04 08:45'), color='r', ls='--', lw=1)
    ax.set_ylabel(f'{det}: Q / 1e12 p [nC]'); ax.grid(alpha=.3)
    lq = np.log(r.q.values)
    pre, post = r[r.lead == 'pre'], r[r.lead == 'post']
    tl.append(dict(det=det, n_runs=len(r), median_q=float(np.median(r.q)), rms_ln_runs=float(np.std(lq, ddof=1)), mad_ln_runs=float(1.4826 * np.median(np.abs(lq - np.median(lq)))),
                   median_subrun_scatter_ln=float(np.nanmedian(r.sub_scatter)),
                   pre_median=float(pre.q.median()), post_median=float(post.q.median()), n_pre=len(pre), n_post=len(post),
                   post_over_pre=float(post.q.median() / pre.q.median()) if len(pre) and len(post) else np.nan,
                   # run-to-run rms in the 2 weeks before the removal only (excludes any step)
                   rms_ln_pre=float(np.std(np.log(pre.q), ddof=1)) if len(pre) > 2 else np.nan, rms_ln_post=float(np.std(np.log(post.q), ddof=1)) if len(post) > 2 else np.nan))
axs[0].legend(fontsize=7); axs[0].set_title('Flash charge per 1e12 protons at the production setpoint (drift 700 V, A540 B540 C525 D520 V, 90/10); red = lead removal', fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(L.FIG, 'timeline_production.png'), dpi=130); plt.close(fig)
tl = pd.DataFrame(tl); tl.to_csv(os.path.join(R, 'timeline_summary.csv'), index=False); print(tl.round(3).to_string())

# ---------------------------------------------------------------- overview of all Q(V) curves (gas, target) for context
fig, axs = plt.subplots(1, 4, figsize=(15, 4))
fam_def = {'no target 95/5 (14-24)': (rng(14, 25), '#1f4e79'), 'Marex 90/10 (32-37)': (rng(32, 38), '#2e8b57'), 'B4C 90/10 (38-40)': ([38, 39, 40], '#b8860b'),
           '3He 90/10 (41,42)': ([41, 42], '#c0504d'), '3He 95/5 (43-51)': (rng(43, 52), '#7f3f98'), '3He 90/10 (57,67,79)': ([57, 67, 79], '#555555')}
for ax, det in zip(axs, 'ABCD'):
    for l, (rr, col) in fam_def.items():
        s = L.sel(a, rr, det, None, per='p')
        s = s[(s.drift_v > 690) | (s.drift_v.between(790, 810))]
        ax.plot(s.resist_v, s.y, '.', color=col, ms=4, label=l, alpha=.7)
    ax.set_yscale('log'); ax.set_title('chamber ' + det, fontsize=10); ax.set_xlabel('resist HV [V]'); ax.grid(alpha=.3, which='both')
axs[0].set_ylabel('Q per 1e12 protons [nC]'); axs[0].legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(L.FIG, 'overview_all_curves.png'), dpi=130); plt.close(fig)

pd.set_option('display.width', 250)
print(comb.round(3).to_string())
