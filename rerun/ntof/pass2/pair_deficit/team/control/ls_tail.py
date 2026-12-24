"""Above the capture limit? wall+plastic+liquid energy (muon scales) of single tracks: fraction = alpha (beam-correlated) + cosmic*(1/R)"""
import pandas as pd,numpy as np
T=pd.read_parquet('stack_single.parquet'); T=T[(T.arm=='A')]; K=8.915; T['L']=T.l_amp_on.fillna(0)/K; T['pt']=T.dca_axis_mm<40
E=np.array([12,15,20,25,30,35,40,45,50,55,60,67,75.])
for lab,s in (('all',T.P>3),('pointing<40mm',(T.P>3)&T.pt)):
  for name,m in (('LS>1.8 MeV',T.L>1.8),('LS>4.5',T.L>4.5),('P+LS>8.5',(T.L>1.8)&(T.P+T.L>8.5)),('P+LS>10',(T.L>1.8)&(T.P+T.L>10)),('P+LS>12',(T.L>1.8)&(T.P+T.L>12))):
    n=np.histogram(T.ms[s],E)[0]; k=np.histogram(T.ms[s&m],E)[0]; u=E[:-1]>=25; f=k/n; e=np.sqrt(np.maximum(k,1))/n; R=n/np.diff(E); x=R[u].mean()/R[u]
    X=np.c_[np.ones(u.sum()),x]; W=1/e[u]**2; C=np.linalg.inv(X.T@(X*W[:,None])); b=C@X.T@(W*f[u]); print(f'{lab:14s} {name:10s} beam part {100*b[0]:.3f}+-{100*C[0,0]**.5:.3f} %  flat part (at mean rate) {100*b[1]:.3f}+-{100*C[1,1]**.5:.3f} chi2 {((f[u]-X@b)**2*W).sum():.1f}/7 | 12-15,15-20,20-25: {np.round(100*f[:3],3)} late {np.round(100*f[u],3)}')
