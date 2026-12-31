"""fy.py -- fast-neutron products near the capsule with the corrected beam axes, 13.5-900 MeV; per nominal pulse"""
import pandas as pd,numpy as np,re,os
from ear2_beam import flux
n,e=flux.per_pulse(); lo,hi=e[:-1],e[1:]; f=np.clip((np.log(np.minimum(hi,9e8))-np.log(np.maximum(lo,1.35e7)))/np.log(hi/lo),0,1); tot=(n*f).sum()
HL={(6,10):'10C 19.3s',(7,16):'16N 7.1s',(9,20):'20F 11s',(10,23):'23Ne 37s',(12,23):'23Mg 11.3s',(13,25):'25Al 7.2s',(13,26):'26Al',(14,27):'27Si 4.1s',(5,12):'12B',(12,27):'27Mg',(4,11):'11Be 13.8s',(6,11):'11C',(3,8):'8Li',(13,28):'28Al',(11,25):'25Na'}
for t in('fast_new','fast_incl'):
    if not os.path.exists(f'sim/{t}_tally.csv'): continue
    N=int(re.search(r'Run Summary.*events (\d+)',open(f'sim/{t}.log').read()).group(1)); w=tot/N; d=pd.read_csv(f'sim/{t}_tally.csv'); d=d[d.kind.isin([4,6])]; d['nuc']=[HL.get((z,a)) for z,a in zip(d.Z,d.A)]; d=d[d.nuc.notna()]; d['where']=np.where(d.name.str.startswith('He3Cap')|d.name.str.contains('He3Gas'),'capsule',np.where(d.name.str.contains('coil'),'coil',np.where(d.tag=='setup','rest of set-up','hall')))
    q=d.groupby(['nuc','kind','where']).n.sum().unstack().fillna(0); print(t,'flux %.3g, weight %.2f, events %d'%(tot,w,N)); print((q*w).round(0).to_string()); print(' raw 26Al capsule',d[(d.nuc=='26Al')&(d['where']=='capsule')].groupby(['kind','name']).agg(n=('n','sum'),Eexc=('sumE_eV','mean')).to_string())
