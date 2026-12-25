"""tcomp.py -- time shape 1-20 ms of the hydrogen window (1.0-1.75 MeV) and hard singles, data (12B removed) / Geant4, 3He -> tcomp.csv"""
from mcdata import *
SCL=1.2; X={c:load(G[c]) for c in('none','3He','3He prod','B4C')}; g=gains(X,X['3He prod'],list(MV),MV); F=dict(none=.154,B4C=.314,**{'3He':.9,'3He prod':1})
P,H,Q,TE,AE=X['3He prod']; ii=np.arange(np.searchsorted(TE,.99),np.searchsorted(TE,19.9)+1,3); l,m_=np.searchsorted(TE,[31.9,63.]); O=dict(t=TE[ii[:-1]]); ex=lambda a,b:np.exp(-a/29.14)-np.exp(-b/29.14)
W=dict(H=(1.,1.75),hard=(3.,7.))
for w,(a,b) in W.items():
    cnt=lambda c,i,j:sum(np.diff(cum(X[c][1][k][:,i:j].sum((0,1)),AE/(MV[k]*SCL*g[c,k][1]),np.array([a,b])))[0] for k in MV)/X[c][2].sum()
    lt=cnt('3He prod',l,m_)/ex(TE[l],TE[m_])
    for c in X: O[f'{w}_{c}']=np.array([cnt(c,i,i+3)-F[c]*lt*ex(TE[i],TE[i+3]) for i in ii[:-1]])
    for k in MC: d=MC[k]; n=sum(np.histogram(d.t[(d[q]>=a)&(d[q]<b)],TE[ii])[0] for q in('p0','p1')); O[f'{w}_{k}']=n*d.w[0]; O[f'e{w}_{k}']=n**.5*d.w[0]
O=pd.DataFrame(O); O['rH']=O['H_3He']/O.H_s3he; O['rhard']=O.hard_3He/O.hard_s3he; O['rHnone']=O.H_none/O.H_snone; O['hard/H']=O.hard_3He/O.H_3He; O['hard/H B4C']=O.hard_B4C/O.H_B4C; O['hard/H none']=O.hard_none/O.H_none; O.to_csv(D+'tcomp.csv',index=False); print(O.round(2).T.to_string())
d=MC['s3he']; q=d[(d.p0>1)&(d.p0<1.75)&(d.t>1)&(d.t<20)]; print(q['first'].value_counts().head(8))
