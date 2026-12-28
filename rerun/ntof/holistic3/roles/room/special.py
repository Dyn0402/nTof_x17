"""special.py -- target-specific part per time window: data difference / Geant4 difference (interim_time.csv, early/tcomp.csv)"""
import pandas as pd,numpy as np
t=pd.read_csv('interim_time.csv').set_index(['set','t0']); d=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/early/tcomp.csv')
g=lambda s,k:t.loc[s][k].to_numpy(); n=8; print('t0',d.t[:n].round(2).tolist())
for k,a in(('H','H'),('hard','hard')):
    D={c:d[f'{a}_{c}'].to_numpy()[:n] for c in('none','3He','B4C','3He prod')}; f=lambda x:np.round(x,2).tolist()
    for lab,x,p,q in(('3He-none / (he-jn)',D['3He']-D['none'],'he','jn'),('3He-none / (w20-jn)',D['3He']-D['none'],'w20','jn'),('3He-B4C / (he-b4)',D['3He']-D['B4C'],'he','b4h'),('3He-B4C / (w20-b4)',D['3He']-D['B4C'],'w20','b4h')):
        m=g(p,k)-g(q,k); e=np.hypot(g(p,'e_'+k),g(q,'e_'+k)); print(k,lab,f(x/m),'err',f(abs(x/m)*e/abs(m)),'sum',round(x.sum()/m.sum(),2),'+-',round(abs(x.sum()/m.sum())*np.sqrt((e**2).sum())/m.sum(),2),'data',round(x.sum()),'mc',round(m.sum()))
    miss=D['3He']-g('w20',k); print(k,'missing with w20',f(miss),'missing/3He data',f(miss/D['3He']))
