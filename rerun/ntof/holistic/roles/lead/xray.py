"""Independent look at close's X-ray points: energy spectrum in run halves and in beam-off muons, share of point pairs per half."""
import pandas as pd,numpy as np
C='/media/ucla/work/ntof_pass2/holistic/close/'; b=pd.read_parquet(C+'blobs.parquet'); print(b.shape,b.columns.tolist()); print(b.head(2).T.to_string())
for f in('pairb_beam','pairb_cosmic'): d=pd.read_parquet(C+f+'.parquet'); print(f,len(d),d.columns.tolist())
from scipy.optimize import curve_fit
g=lambda x,a,m,s,b:a*np.exp(-.5*((x-m)/s)**2)+b; ed=np.arange(1.5,4.8,.3); c=(ed[1:]+ed[:-1])/2
b['rn']=b.run.str[4:].astype(int); b=b[b.s<100]
S={'beam early runs':(b['sample']=='beam')&(b.rn<=b.rn[b['sample']=='beam'].median()),'beam late runs':(b['sample']=='beam')&(b.rn>b.rn[b['sample']=='beam'].median()),'beam-off muons':b['sample']!='beam'}
for a in 'AC':
    for k,m in S.items():
        h=np.histogram(b.E[m&(b.arm==a)],ed)[0]
        try: p,v=curve_fit(g,c,h,p0=[h.max(),3,.5,2],sigma=np.sqrt(h+1)); print(a,k,(m&(b.arm==a)).sum(),h,'peak %.2f+-%.2f keV, height/err %.1f'%(p[1],v[1,1]**.5,p[0]/v[0,0]**.5))
        except Exception as e: print(a,k,h,e)
B=pd.read_parquet(C+'pairb_beam.parquet'); T=B[B.ms.between(25,76)].copy(); T['rn']=T.run.str[4:].astype(int); med=T.rn.median()
for a in 'AC':
    for n,q in(('early',T[(T.arm==a)&(T.rn<=med)]),('late',T[(T.arm==a)&(T.rn>med)])): f=(q.fm>=.85); print(a,n,len(q),'share removed %.3f+-%.3f'%(f.mean(),(f.mean()*(1-f.mean())/len(q))**.5))
