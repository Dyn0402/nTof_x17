"""anasrc.py -- triggers per capture (all four arms, scint's final edges) for captures at given places/materials: sim/c_*.parquet from srcrun.sh -> src_table.csv. Topology of the triggers as in ana1.py."""
import glob,numpy as np,pandas as pd
from ana2 import PE,WE
from ana1 import smear
rng=np.random.default_rng(3); O=[]
VOL=dict(front='TestLayer',back='TestLayer',wrap='BackScintTape',al='Mech',board='TestLayer')
for f in sorted(glob.glob('sim/c_*.parquet')):
    k=f[6:-8]
    if k=='t': continue
    d=pd.read_parquet(f); c=pd.read_csv(f[:-8]+'_tally.csv',keep_default_na=False); v=VOL[k.split('_')[0]]; m=c.vol.str.startswith(v)&(c.proc=='nCapture'); n=c[m].n.sum(); d=d[d.capture_vol.str.startswith(v)]; a=d.armID.to_numpy(int)
    G=smear(d[['g0','g1','g2','g3']].to_numpy(float),.08); P=smear(d[['pL','pR']].to_numpy(float),.06); ok=(G>=WE[a]).any(1)&(P>=PE[a]).any(1); q=d[ok]; G,P=G[ok],P[ok]; g=G.argmax(1); b=P.argmax(1); N=len(q); fr=lambda x:(x.mean(),(x.mean()*(1-x.mean())/max(N,1))**.5)
    o=dict(source=k,captures=n,trig=N,per_capture=N/n,err=N**.5/n)
    for nm,x in dict(w16=G.max(1)>.76,ng2=(G>=.285).sum(1)>=2,cross=((g==0)&(b==1))|((g==3)&(b==0)),outer=(g==0)|(g==3),trk=(q.nok>=1).to_numpy(),inw=(q.tp<q.tw).to_numpy(),pgt65=(P.max(1)>6.5)).items(): o[nm],o['e_'+nm]=fr(x)
    O.append(o)
O=pd.DataFrame(O); O.to_csv('src_table.csv',index=False); print(O[[c for c in O if not c.startswith('e_')]].round(5).to_string())
