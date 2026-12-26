"""spread.py -- (1) does the dedicated / parasitic ratio change between run groups?  (2) X-ray points (point_like) per own trigger and per other-arm trigger, in time, against time"""
from lib import *; import cr3
RR=cr3.ratio(); O=pd.read_csv('ratio_raw.csv'); O=O[O.j<20]; G=[84,100,104,112,118,132,147,156,163]; O['g']=pd.cut(O.run,G,right=False,labels=[f'{a}-{b-1}' for a,b in zip(G,G[1:])]); R=[]
for a in 'AC':
    q=O[(O.arm==a)&(O.j>=3)&(O.j<12)].groupby(['g','j','ded'],observed=True)[['n','i','l']].sum().reset_index(); q['k']=q.i-RR[a][0]*q.l; P=q[q.ded==0].set_index(['g','j']); D=q[q.ded==1].set_index(['g','j']); r=(D.k/D.n)/(P.k/P.n); e=r*np.sqrt(1/D.i.clip(lower=1)+1/P.i); x=pd.DataFrame(dict(r=r,e=e)); m=(x.r/x.e**2).groupby('j').sum()/(1/x.e**2).groupby('j').sum(); print(a); print(x.r.unstack('j').round(2).to_string()); 
    for j in range(3,12): z=x.xs(j,level='j'); c=(((z.r-m[j])/z.e)**2).sum(); s=np.sqrt(max(z.r.var(ddof=1)-(z.e**2).mean(),0)); R.append((a,j+1,round(m[j],3),round(c,1),len(z)-1,round(s,3),round(s/m[j],3)))
R=pd.DataFrame(R,columns=['arm','lo','mean','chi2','dof','true_spread','rel']); R.to_csv('ratio_spread.csv',index=False); print(R.to_string())
T=trg(['ms','ded','flags','trig_A','trig_C'],subs=[s for s in SUBS if RUN[s]>=84]); T=T[T['flags']]; E=np.r_[1:13,16,20,25,30,50,76.].astype(float); X=[]
for a in 'AC':
    q=pd.read_parquet(f'cache/q_{a}.parquet',columns=['ms','ded','own','wall','point_like','trig_A','trig_B','trig_C','trig_D']); q=q[q.point_like&(q.trig_A|q.trig_B|q.trig_C|q.trig_D)]
    for c in (0,1):
        t=T[T.ded==bool(c)]; no=np.histogram(t.ms[t['trig_'+a]],E)[0]; nx=np.histogram(t.ms[~t['trig_'+a]],E)[0]; g=q[q.ded==bool(c)]; ko,kx=np.histogram(g.ms[g.own],E)[0],np.histogram(g.ms[~g.own&~g.wall],E)[0]; X.append(pd.DataFrame(dict(arm=a,ded=c,lo=E[:-1],hi=E[1:],own=1e3*ko/no,e_own=1e3*np.sqrt(ko)/no,oth=1e3*kx/nx,e_oth=1e3*np.sqrt(kx)/nx)))
X=pd.concat(X); X.to_csv('xray_points.csv',index=False); print(X.pivot(index='lo',columns=['arm','ded'],values=['own','oth']).round(2).to_string())
