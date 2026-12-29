"""need2.py -- how much of an element at the counters gives the missing hard pulses: fluence (2200 m/s) from Geant4's hydrogen captures in the same part, efficiency from cascade runs (hard/topo.csv, topo2.csv) -> need2.csv"""
import numpy as np,pandas as pd
t=pd.read_parquet('../hallfe/tal.parquet'); t=t[(t.kind==1)&(t.Z==1)&t.tb.between(25,35)]; t['w']=t.w*np.where(t.tb==35,.45,1); A=6.022e23; P=('none','B4C','3He')
MISS=dict(none=(84,20),B4C=(181,23),**{'3He':(660,62)}); NOL=dict(none=(125,15),B4C=(223,20),**{'3He':(692,61)}); T=pd.concat([pd.read_csv('../hard/topo.csv'),pd.read_csv('topo2.csv')]).set_index('src').hard_per1e3/1e3
bar_kg=8*20*30*2.0*1.032/1e3; liq_kg=4*6.5*.86; wl_kg=2.4768
def phi(pre,kg,fH,p): return t[(t.per==p)&t.name.str.startswith(pre)].w.sum()/(kg*1e3*fH/1.008*A*.3326e-24)
F={'bars':[phi(('BackScintL','BackScintR'),bar_kg,.085,p) for p in P],'walls':[phi('PlasticScint',wl_kg,.085,p) for p in P],'liquid':[phi('LiqScint',liq_kg,.122,p) for p in P]}; print({k:np.round(v,1) for k,v in F.items()})
XS=dict(Fe=(2.56,55.85),Cu=(3.78,63.55),Cl=(33.5,35.45)); EFF={('bars','Fe'):T.f_bar,('bars','Cu'):T.u_bar,('bars','Cl'):T.c_bar,('walls','Fe'):T.f_wall,('walls','Cl'):T.c_wall,('liquid','Fe'):T.f_ls}
R=[]
for (pl,el),e in EFF.items():
    s,a=XS[el]; per=s*1e-24*A/a*1e3; r=dict(place=pl,el=el,eff_per_1e3=1e3*e)
    for i,p in enumerate(P): f=F[pl][i]; r['pulses_per_kg_'+p]=per*f*e; r['kg_'+p]=MISS[p][0]/(per*f*e) if f else np.nan; r['kg_nolead_'+p]=NOL[p][0]/(per*f*e) if f else np.nan
    for nm,M in(('lead',MISS),('nolead',NOL)):
        y=np.array([M[p][0] for p in P]); v=np.array([M[p][1] for p in P])**2+(.1*y)**2; m=np.array(F[pl]); k=(y*m/v).sum()/(m*m/v).sum(); r['chi2_targets_'+nm]=((y-k*m)**2/v).sum()
    R.append(r)
R=pd.DataFrame(R); R.to_csv('need2.csv',index=False); pd.set_option('display.width',250); pd.set_option('display.max_columns',30); print(R.round(2).to_string())
