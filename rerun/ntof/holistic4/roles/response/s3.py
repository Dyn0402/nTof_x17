"""s3.py -- joint fit of both scans with a free rate factor w of run 224489 (beam filter, cabling), per bar. -> scan_w.csv"""
import warnings; warnings.filterwarnings('ignore'); import s2; from s2 import *
K0=s2.K.copy(); O=[]
for b in BARS:
    T1=tab(224466,b)
    for w in(.6,.7,.8,.9,1.,1.1,1.25,1.4):
        s2.K=K0*w; T2=tab(224489,b); s2.K=K0; T=pd.concat([T1,T2],ignore_index=True); u,e,_,_,c2,nd=fit(T); O.append(dict(bar=b,w=w,chi2=c2,ndf=nd,m0=u[2],beta=u[3],kap=u[4],R=np.exp(u[5])))
    d=pd.DataFrame([o for o in O if o['bar']==b]); print(b,d.chi2.round(0).tolist(),d.R.round(2).tolist(),d.m0.round(0).tolist(),flush=True)
pd.DataFrame(O).to_csv('scan_w.csv',index=False)
