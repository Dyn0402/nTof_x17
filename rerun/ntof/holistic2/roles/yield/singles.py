"""singles.py -- wall and plastic singles per proton per arm in 4-12 and 40-79 ms, runs with own reduction (cosmics/background not subtracted), and triggers in windows without protons before and after 28 July -> singles.csv"""
import numpy as np,pandas as pd,glob,os
D='/media/ucla/work/ntof_pass2/holistic/yields/'; TB=np.r_[np.arange(.8,10,.2),np.arange(10,80.1,1)]; c=(TB[1:]+TB[:-1])/2; R=[]
for r in(224540,224548,224570,224640,224672,224700,224715):
    z=np.load(f'{D}coinc/pairs_{r}.npz'); pi=dict(zip(z['ix_BunchNumber'],z['ix_PulseIntensity'])); q=sum(pi.get(b,0) for b in z['bunches'])/7e12; n=len(z['bunches'])
    for w,(l,h) in dict(early=(4,12),late=(40,79)).items():
        m=(c>l)&(c<h); d=dict(run=r,w=w,Q=round(q),perbunch=q/n); 
        for i,a in enumerate('ABCD'): d['W'+a]=z['HW'][i][m].sum()/q; d['P'+a]=z['HP'][i][:,m].sum()/q
        R.append(d)
R=pd.DataFrame(R); R.to_csv('singles.csv',index=False)
for w in('early','late'): x=R[R.w==w].set_index('run'); k=[c for c in x if c[0] in 'WP' and len(c)==2]; x[k]=x[k]/x.loc[[224640,224672],k].mean(); print(w); print(x[['Q','perbunch']+k].round(3).to_string())
Z=pd.read_csv(D+'zero_table.csv'); Z=Z[(Z.run!=224529)&(Z.gap>2.3)]; Z['per']=np.where(Z.run<224590,'before 28 Jul','after')
for (p),g in Z.groupby('per'):
    T=.0792*len(g); A=np.c_[np.ones(len(g)),g['28Al']]; y=g.w15/.0792; W=np.sqrt(.0792**2/np.maximum(g.w15,1)); co,*_=np.linalg.lstsq(A*np.array(1/W)[:,None],y/W,rcond=None); cv=np.linalg.inv((A/np.array(W)[:,None]**2).T@A); print(p,'runs',sorted(g.run.unique()),len(g),'windows: triggers without protons %.1f+-%.1f Hz'%(g.n.sum()/T,g.n.sum()**.5/T),'28Al in wall singles %.2f+-%.2f Hz per pulse, constant %.0f+-%.0f Hz'%(co[1],cv[1,1]**.5,co[0],cv[0,0]**.5),'p50 %.0f+-%.0f Hz'%(g.p50.sum()/T,g.p50.sum()**.5/T))
