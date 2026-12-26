"""shape.py -- chamber-born or a larger capsule tail?  (1) |s| spectrum 60-300 mm per arm (odd runs): plastic+wall fixed from fit.py, chamber and capsule tail (crosser kink shape, tail2 method iii) free, 10 % per bin on the simulation.  (2) raw kinks of crossers beyond 417 mrad.  -> shape.csv"""
import numpy as np,pandas as pd; from scipy.optimize import nnls
S=pd.read_csv('sspec.csv'); J=pd.read_parquet('cache/cross.parquet'); J=J[J.cross&(J.sl.abs()>40)]; T=pd.read_csv('tail2.csv'); g=np.random.default_rng(2); R=[]; TT={}; E=np.arange(60,301,20)
for a in 'ACD':
    ks=[]
    for e,sg in((('A',1),('C',-1)) if a=='D' else ((a,1 if a=='A' else -1),)): ks.append(J[(J['T']*sg>.6)&J['own'+e]]['k'+e].to_numpy())
    k=np.concatenate(ks); lam=T[(T.arm==a)&(T.m=='iii')].lam.iloc[0]; n=(abs(k)>.417).sum(); n2=(abs(k)>.25).sum(); print(a,'crossers',len(k),'kink > 417 mrad:',n,'= %.2f+-%.2f %%'%(100*n/len(k),100*max(n,1)**.5/len(k)),' > 250 mrad: %.2f+-%.2f %%'%(100*n2/len(k),100*n2**.5/len(k)))
    TT[a]=t=np.histogram(abs(g.normal(size=400000)*7.2+240*g.choice(k,400000)),E)[0]/4e5   # unscaled: raw measured kink
    q=S[(S.arm==a)&(S.lo>=60)]; fix=(q.plastic+q.wall).to_numpy(); y=q.data.to_numpy()-fix; er=np.hypot(q.e,.10*q.data).to_numpy()
    for nm,M in(('both',[q.chamber.to_numpy(),t]),('tail only',[t]),('chamber only',[q.chamber.to_numpy()])):
        A=np.array(M).T; c,_=nnls(A/er[:,None],y/er); chi=(((y-A@c)/er)**2).sum(); cv=np.linalg.inv((A/er[:,None]).T@(A/er[:,None])); d=dict(arm=a,fit=nm,chi2=chi,dof=12-len(M)); d.update({k_:v for k_,v in zip(['chamber','tail'] if nm=='both' else ['tail'] if nm=='tail only' else ['chamber'],c)}); d.update(tail_err=cv[-1,-1]**.5 if nm!='chamber only' else np.nan, ch_err=cv[0,0]**.5 if nm!='tail only' else np.nan); d['tail60_%']=100*d.get('tail',0)*t.sum(); R.append(d)
R=pd.DataFrame(R); R.to_csv('shape.csv',index=False); pd.DataFrame(TT,index=E[:-1]).to_csv('tailshape.csv',index_label='lo'); print(R.round(2).to_string())
