import pandas as pd, numpy as np, json, os
R='results'
r=pd.read_csv(f'{R}/comparison_ratios_per_chamber.csv'); r=r[(r.per=='p')]
c=pd.read_csv(f'{R}/comparison_ratios_combined.csv')
m=pd.read_csv(f'{R}/comparison_config_matching.csv')
cr=pd.read_csv(f'{R}/config_rates.csv')
out=[]
def fmt(x,e): return f'{x:.2f} ± {x*e:.2f}'
for key in ['a_target_vs_none_95_5','a2_target_vs_none_late3He','b_pb_filter','c_b4c_vs_3he','d_lead_removal','d2_lead_removal_wide','e1_marex_vs_none','e2_gas_3he']:
    t=r[r.comparison==key]
    out.append(f'\n**{key}**\n')
    out.append('| configuration / reference | A | B | C | D | combined (stat+scatter ⊕ gain-drift systematic) | chambers agree? (chi2 of 4, spread in ln) |')
    out.append('|---|---|---|---|---|---|---|')
    for cfg,g in t.groupby('cfg',sort=False):
        cells=[]
        for d in 'ABCD':
            x=g[g.det==d]
            if len(x)==0 or not np.isfinite(x.ratio.iloc[0]): cells.append(('n/a: '+(x.status.iloc[0][:28] if len(x) else 'no data')))
            else:
                x=x.iloc[0]; cells.append(fmt(x.ratio,x.ln_err)+(' (no overlap!)' if 'NO OVERLAP' in x.status else ''))
        cc=c[(c.comparison==key)&(c.cfg==cfg)]
        if len(cc):
            cc=cc.iloc[0]; comb=f'**{cc.ratio:.2f}** [{cc.ratio_lo:.2f}, {cc.ratio_hi:.2f}] (stat {cc.ln_stat*100:.0f}%, scatter {cc.ln_scatter_mean*100:.0f}%, sys {cc.sys_ln*100:.0f}%)'; ag=f'{cc.chi2_chambers:.1f} / {cc.spread_ln:.2f} ({cc.n_det} ch.)'
        else: comb='-'; ag='-'
        ref=g.ref.iloc[0]
        out.append(f'| {cfg} / {ref} | '+' | '.join(cells)+f' | {comb} | {ag} |')
    v=g.status.iloc[0]; 
    out.append('\nstatus: '+'; '.join(f'{d}: {s}' for d,s in zip(t.det,t.status) if d in 'ABCD' and t.cfg.iloc[0]==t.cfg.iloc[0])[:0])
    mm=m[m.comparison==key]
    out.append('\nMatching:\n\n| config | runs | first sub-run | last | gas | target | filter | drift V | triggers | usable sub-runs A/B/C/D | median pulse rate [Hz] | median Mp/pulse |\n|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _,x in mm.iterrows():
        q=cr[(cr.comparison==key)&(cr.cfg==x.cfg)]
        nu=eval(x.n_usable) if isinstance(x.n_usable,str) else x.n_usable
        out.append(f"| {x.cfg} | {x.runs} | {x['first']} | {x['last']} | {x.gas} | {x.target} | {x.beam_filter[:12]} | {x.drift_median:.0f} | {x.trig} | {nu['A']}/{nu['B']}/{nu['C']}/{nu['D']} | {q.rate_median_hz.iloc[0]:.2f} | {q.Mp_per_pulse_median.iloc[0]:.1f} |")
ctl=pd.read_csv(f'{R}/controls_ratios.csv'); ctl=ctl[ctl.per=='p']
out.append('\n**Controls (same configuration, different time; ratio later/earlier)**\n\n| control | A | B | C | D |\n|---|---|---|---|---|')
for k,g in ctl.groupby('comparison',sort=False):
    cells=[]
    for d in 'ABCD':
        x=g[g.det==d]; cells.append(fmt(x.ratio.iloc[0],x.ln_err.iloc[0]) if len(x) else 'n/a')
    out.append(f'| {k} ({g.cfg.iloc[0]} / {g.ref.iloc[0]}) | '+' | '.join(cells)+' |')
open(f'{R}/tables.md','w').write('\n'.join(out))
print('\n'.join(out))
