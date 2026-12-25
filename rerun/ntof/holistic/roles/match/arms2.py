"""arms2.py -- second arm with a full wall x plastic leg, physical time frame, accidental-subtracted -> arms2.csv, tof_ac.npz"""
from common import *; import pandas as pd,numpy as np
WE=[26,35,38,37];PE=[112,136,151,130]; TB=np.array([1,3,6,12,20,25,35,50,76]); N=np.zeros((4,8)); S=np.zeros((4,4,8)); C=S.copy(); H={(i,j):0 for i in range(4) for j in range(4)}; B=np.arange(-25,25.5,.5)
for run,sub in subruns():
    k=pd.read_parquet(f'flags3/{run}_{sub}.parquet',columns=['t_ns','arm','matched']); q=k[k.matched==1]; np.add.at(N,(q['arm'].values,np.clip(np.digitize(q.t_ns/1e6,TB)-1,0,7)),1)
    d=pd.read_parquet(f'arms/{run}_{sub}.parquet'); tb=np.clip(np.digitize(d.t_ns/1e6,TB)-1,0,7)
    for j,a in enumerate('ABCD'):
        for pre,X in(('',S),('c_',C)):
            m=(d[f'{pre}wmv_{a}']>.85*WE[j])&(d[f'{pre}pmv_{a}']>.85*PE[j])&((d[f'{pre}tp_{a}']-d[f'{pre}tw_{a}']).abs()<12)&(d.trg!=j); np.add.at(X,(d.trg[m].values,np.full(m.sum(),j),tb[m]),1)
            if not pre:
                l=m&(d.t_ns>25e6)
                for i in range(4): H[(i,j)]=H[(i,j)]+np.histogram(d['tw_'+a][l&(d.trg==i)],B)[0]
f=S.sum((0,1))/N.sum(0); fc=C.sum((0,1))/N.sum(0); print('time bins',TB); print('second arm fraction %',(100*f).round(3)); print('accidental %',(100*fc).round(3)); L=slice(5,8)
print('late matrix % (row trigger arm)'); print((100*(S-C)[:,:,L].sum(2)/N[:,L].sum(1)[:,None]).round(3)); np.savez('tof_ac.npz',B=B,**{f'h{i}{j}':H[(i,j)] for i in range(4) for j in range(4) if i!=j})
for i,j in((0,2),(2,0),(1,3),(3,1),(0,1),(1,0)): h=H[(i,j)]; print('ABCD'[i],'->','ABCD'[j],h.sum(),'per ns -12..12',h.reshape(-1,2).sum(1)[13:37])
pd.DataFrame(dict(t_lo=TB[:-1],t_hi=TB[1:],n=N.sum(0),second_arm=S.sum((0,1)),accidental=C.sum((0,1)))).to_csv('arms2.csv',index=False)
