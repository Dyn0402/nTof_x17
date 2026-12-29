"""halves.py -- run halves for P(wall) (+-40 ns, spec's response, cosmics removed) and for the crossers -> halves.csv"""
import numpy as np,pandas as pd
R=[]; C=np.load('cos.npy')[:,:,:5].sum((0,2)); w=pd.concat([pd.read_parquet(f'nr/wide_{i}.parquet',filters=[('t','>=',42),('t','<',79)]) for i in(0,1)]); w=w[(w.E>=w.Eo)&(w.E>=3)&(w.E<9)]
for h in(0,1): q=w[w.f%2==h]; nb=5632/2; k=C*nb*.037; a,b=(q.x>1).sum()-k[0],(q.x<=1).sum()-k[1]; R.append(dict(what='P late 3-9',half=h,val=a/(a+b),e=(a*b)**.5/(a+b)**1.5))
for lo,hi in((42,50),(50,60),(60,79)): q=w[(w.t>=lo)&(w.t<hi)]; k=C*5632*(hi-lo)/1e3; a,b=(q.x>1).sum()-k[0],(q.x<=1).sum()-k[1]; R.append(dict(what=f'P {lo}-{hi} ms',half=-1,val=a/(a+b),e=(a*b)**.5/(a+b)**1.5))
d=pd.read_parquet('cross_ev.parquet'); d=d[(d.run>=84)&(d.t>25)&(d.t<76)&(d.EY>3)&(d.EY<9)&((d.X+d.Y).isin(['AC','CA','BD','DB']))]
for h in(0,1): q=d[(d.run//2)%2==h]; p=(q.wY>1).mean(); R.append(dict(what='crossers, 4 directions, raw',half=h,val=p,e=(p*(1-p)/len(q))**.5))
R=pd.DataFrame(R); R.to_csv('halves.csv',index=False); print(R.round(4).to_string())
e=pd.read_parquet('/media/ucla/work/ntof_pass1/ana/scint_stack/ana/eff.parquet'); print(e.columns.tolist()); q=e[e.astype(str).apply(lambda r:'wall' in ' '.join(r.values),axis=1)]; print(q.head(40).to_string()[:6000])
