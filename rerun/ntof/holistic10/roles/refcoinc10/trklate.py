"""trklate.py -- late tracks of A, C (34-74 ms, coinc10 tpairs): falling (12B) and constant (cosmic) part of tags and partners, on / off capsule"""
import sys; sys.path.insert(0,'../coinc10'); import numpy as np,pandas as pd,tdata; from coin import OPP
d=tdata.load(); R=pd.read_parquet('../coinc10/tpairs.parquet'); n=pd.read_csv('../coinc10/tn.csv'); R=R[R.arm!=R.a2]; I='ABCD'.index; R['rel']=[int(OPP[I(a)]==I(b)) for a,b in zip(R.arm,R.a2)]; R['o']=0.
for k,g in R.groupby(['arm','kind','a2','ch']): x=g.dt[g.dt.abs()<80]; h,e=np.histogram(x,np.arange(-80,81,2)); s=np.convolve(h,np.ones(4),'same'); c=e[s.argmax()]; R.loc[g.index,'o']=x[(x-c).abs()<10].median()
R['d']=R.dt-R.o; on=R.d.abs()<9; E=np.linspace(34,74,9); tau=29.14; X=tau*(np.exp(-E[:-1]/tau)-np.exp(-E[1:]/tau)); A=np.c_[X,np.diff(E)]
def fit(v,e=None):
    w=1/np.maximum(v if e is None else e**2,1); C=np.linalg.inv((A.T*w)@A); p=C@(A.T*w)@v; return p,np.sqrt(np.diag(C)),(w*(v-A@p)**2).sum()
for o in(0,1):
    for a in'AC':
        q=d[(d.arm==a)&(d.win==1)&(d.off==o)]; h=np.histogram(q.ms,E)[0]; p0,e0,c=fit(h); print('on ' if o==0 else 'off',a,'tags n',h.sum(),'used',int(n.n[(n.arm==a)&(n.win==1)&(n.off==o)].iloc[0]),'constant share %.3f+-%.3f chi2/6 %.1f'%(p0[1]*40/h.sum(),e0[1]*40/h.sum(),c))
        for kd in(0,1):
            for r in(0,1): v=np.histogram(R.ms[on&(R.arm==a)&(R.win==1)&(R.off==o)&(R.kind==kd)&(R.rel==r)],E)[0]; p,e,c=fit(v); print('    ','PW'[kd],['nb','op'][r],v.tolist(),'12B part %.3f+-%.3f per 100 12B tags; constant share of partners %.2f+-%.2f chi2 %.1f'%(100*p[0]/p0[0],100*e[0]/p0[0],p[1]*40/v.sum(),e[1]*40/v.sum(),c))
# early tracks: time dependence of the neighbour plastics
B=[3,5,8,11,16]; f=18/1600
for o in(0,1):
    for a in'AC':
        q=d[(d.arm==a)&(d.win==0)&(d.off==o)]; h=np.histogram(q.ms,B)[0]; m=(R.arm==a)&(R.win==0)&(R.off==o)&(R.kind==0)&(R.rel==0); y=np.histogram(R.ms[m&on],B)[0]; z=np.histogram(R.ms[m&(R.d.abs()>100)&(R.d.abs()<900)],B)[0]*f; print('early',['on','off'][o],a,h,' '.join('%.2f+-%.2f'%(100*(u-v)/w,100*(u+v*f)**.5/w) for u,v,w in zip(y,z,h)))
