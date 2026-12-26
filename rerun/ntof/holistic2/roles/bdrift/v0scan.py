"""v0scan.py -- recharge pulses per hour against the set drift voltage and period (HV monitor only; a 1 Hz monitor misses a part of the pulses, the same part at all voltages)."""
import numpy as np,pandas as pd
S=pd.read_csv('sparks.csv'); H=pd.read_parquet('cache/hv.parquet',columns=['t','run','B_d_v0','B_r_imon','B_r_vmon'])
S['big']=(S.imax>=.1)|(S.dip>3); H=H[H.B_r_vmon>400]
for r0,r1 in((1,20),(21,52),(53,57),(58,67),(68,82),(84,132),(133,162)):
    h=H[(H.run>=r0)&(H.run<=r1)].groupby('B_d_v0').size()/3600; s=S[(S.run>=r0)&(S.run<=r1)&S.big].groupby('v0').size()
    print(r0,r1,' '.join(f'{int(v)}V: {s.get(v,0)}/{n:.1f}h={s.get(v,0)/n:.2f}' for v,n in h.items() if n>.2))
# against leakage (beam runs)
H['I']=H.B_r_imon.rolling(301,center=True,min_periods=20).median()-2.13; ht=H.t.to_numpy(); S=S[S.big&(S.run>=68)]; k=np.clip(np.searchsorted(ht,S.t),0,len(ht)-1); S['I']=H.I.to_numpy()[k]; h=H[(H.run>=68)&(H.B_d_v0==700)]; hv=pd.read_csv('hv_subruns.csv')
cos=set(hv[hv['sub'].str.startswith('cos')].run); 
for nm,f in(('beam-type runs',lambda r:~r.isin(cos)),('beam-off runs',lambda r:r.isin(cos))):
    q=[-1,.1,.6,1.2,2,3,6]; a=np.histogram(h.I[f(h.run)],q)[0]/3600; b=np.histogram(S.I[f(S.run)],q)[0]; print(nm,[f'I<{x}: {j}/{i:.1f}h={j/max(i,.01):.2f}+-{j**.5/max(i,.01):.2f}' for x,i,j in zip(q[1:],a,b)])
