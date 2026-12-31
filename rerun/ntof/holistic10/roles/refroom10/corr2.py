"""corr: do the ratios and missing shares differ between targets, common errors shared"""
import numpy as np,pandas as pd
o=np.load('/media/ucla/work/ntof_pass2/holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; j=[L.index('P3-5'),L.index('P5-7')]; R=pd.read_csv('m4.csv',index_col=0); N=200000; g=np.random.default_rng(4); n=g.normal
E=lambda p:'E_3He' if p=='3He' else 'E_none'; sc,fl,ed,oth,eff=n(0,.025,N),n(1,.07,N),n(1,.15,N),np.exp(n(0,.25,N)),n(1,.15,N); wt=n(1,.05,N)
F=dict(none=(1.16,.19),B4C=(.80,.21),**{'3He':(.70,.09)}); A={}; S={}
for p in F:
    d=o['d_'+p][:,j].sum()*(1+1.1*(sc+n(0,.02,N))); a,b=R[p],R[E(p)]; w='hard w(11.4.3)'; mc=n(0,(a['var']+b['var'])**.5,N); al=a.Al+ed*b.Al; ot=a[w]-a.Al+ed*(b[w]-b.Al); A[p]=d/(fl*(al+wt*ot)+mc); S[p]=1-(fl*np.exp(n(0,.25,N))*ot+n(*F[p],N).clip(0)*eff*al+mc)/d
    print(p,'ratio %.2f +- %.2f'%(A[p].mean(),A[p].std()),'share %.2f +- %.2f'%(S[p].mean(),S[p].std()))
for a,b in(('none','3He'),('B4C','3He'),('none','B4C')): x=np.log(A[b]/A[a]); y=S[b]-S[a]; print(a,b,'ln ratio %.3f +- %.3f = %.1f sigma'%(x.mean(),x.std(),x.mean()/x.std()),' share diff %.2f +- %.2f = %.1f sigma'%(y.mean(),y.std(),y.mean()/y.std()))
