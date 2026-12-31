"""miss: data / Geant4 and missing shares with the measured spectra; method of refroom10/toy.py and corr.py (28Al factors, flux 7 %, halo 15 %, others 25 %), 5 % for the spectra of all elements but Al and H, plus the errors of the factors"""
import json,numpy as np,pandas as pd
o=np.load('/media/ucla/work/ntof_pass2/holistic8/soft/obs.npz'); L=[str(x) for x in o['LAB']]; j=[L.index('P3-5'),L.index('P5-7')]; R=pd.read_csv('m_direct.csv',index_col=0); FI=json.load(open('final.json')); N=200000; n=np.random.default_rng(9).normal; w='hard measured'
E=lambda p,l=0:('E_nopb' if l else 'E_3He') if (l or p=='3He') else 'E_none'; F=dict(none=(1.16,.19),B4C=(.80,.21),**{'3He':(.70,.09)}); A={}; S={}; out={}
sc,fl,ed,eff,wt=n(0,.025,N),n(1,.07,N),n(1,.15,N),n(1,.15,N),n(1,.05,N)
for p in F:
    d0=o['d_'+p][:,j].sum(); d=d0*(1+1.1*(sc+n(0,.02,N))); a,b=R[p],R[E(p)]; al0=a.Al+b.Al; ot0=a[w]+b[w]-al0; mc=n(0,(a['var']+b['var'])**.5,N)+n(0,FI[p]['fac'],N); al=a.Al+ed*b.Al; ot=a[w]-a.Al+ed*(b[w]-b.Al)
    A[p]=d/(al+wt*ot+mc); f=n(*F[p],N).clip(0)*eff; S[p]=1-(fl*np.exp(n(0,.25,N))*wt*ot+f*al+mc)/d; m=lambda k:d0-k*al0-ot0; r=dict(data=d0,al_raw=al0,al=F[p][0]*al0,other=ot0,missing=m(F[p][0]),emiss=(S[p]*d).std(),share=m(F[p][0])/d0,eshare=S[p].std(),share_noscale=m(1)/d0,share_limit14=m(1.4)/d0,ratio=d0/(al0+ot0),eratio=A[p].std(),estat=d0/(al0+ot0)*((a['var']+b['var'])+FI[p]['fac']**2)**.5/(al0+ot0),nolead=FI[p]['nolead'],need_other=(d0-F[p][0]*al0)/ot0,need_all=(d0-a.H-b.H)/(al0+ot0-a.H-b.H)); out[p]=r; print(p,{k:round(float(v),3) for k,v in r.items()})
for a,b in(('none','3He'),('B4C','3He'),('none','B4C')): x=np.log(A[b]/A[a]); y=S[b]-S[a]; print(a,b,'ln ratio %.1f sigma'%(x.mean()/x.std()),'share %.1f sigma'%(y.mean()/y.std()))
json.dump({p:{k:float(v) for k,v in r.items()} for p,r in out.items()},open('miss.json','w'),indent=1)
