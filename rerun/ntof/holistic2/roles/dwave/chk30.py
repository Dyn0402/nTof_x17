import pandas as pd,numpy as np,warnings; warnings.filterwarnings('ignore')
s='run_145_stat090_0001'; a=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage3_r4/tracks_{s}.parquet'); f=pd.read_parquet(f'merge/full18/tracks_{s}.parquet')
sel=lambda d:d[(d.arm.astype(str)=='D')&d.gated.astype(bool)&(d.dca_source_mm<40)&d.tag.isin(set(f[f.live_src==1].tag))].drop_duplicates(['tag','event_id'])
j=sel(a).merge(sel(f),on=['tag','event_id'],suffixes=('','_l')); j=j[(j.t_since_flash_ns>30e6)&((j.x_local-j.x_local_l).abs()<3)]
for c in ('q_total','x_q_sum','y_q_sum','q_rel'): print(c,(j[c+'_l']/j[c]).describe()[['25%','50%','75%','mean']].round(4).tolist())
print('ln_gain diff',(j.ln_gain_l-j.ln_gain).describe().round(4).tolist())
for c in ('q_rel','q_total','ln_gain'): print(c,'median pass2',j[c].median(),'live',j[c+'_l'].median())
for n,d in (('p',a),('l',f)):
    d=d[(d.arm.astype(str)=='D')&d.gated.astype(bool)&d.t_since_flash_ns.between(20e6,24e6)]; print(n,len(d),'pointing',(d.dca_source_mm<40).sum(),'wall null',d.wall_D.isna().mean().round(3),'wall all',d.wall_D.mean(),'wall pointing',d[d.dca_source_mm<40].wall_D.mean(),'old',d[d.dca_source_mm<40].coinc_D_old.mean())
