"""anag.py -- triggers per isotropic hard gamma (no Geant4 cascade involved): a ceiling for triggers per capture, because a capture gives at most ~1 gamma above 5 MeV -> gline_table.csv"""
import glob,numpy as np,pandas as pd
from ana2 import PE,WE
from ana1 import smear
O=[]
for f in sorted(glob.glob('sim/g*_*.parquet')):
    d=pd.read_parquet(f); n=int(open(f[:-8]+'_n.txt').read()); a=d.armID.to_numpy(int); G=smear(d[['g0','g1','g2','g3']].to_numpy(float),.08); P=smear(d[['pL','pR']].to_numpy(float),.06); ok=(G>=WE[a]).any(1)&(P>=PE[a]).any(1); q=d[ok]; G,P=G[ok],P[ok]; g=G.argmax(1); b=P.argmax(1); N=len(q)
    O.append(dict(source=f[4:-8],gammas=n,trig=N,per_gamma=N/n,err=N**.5/n,w16=(G.max(1)>.76).mean(),ng2=((G>=.285).sum(1)>=2).mean(),cross=(((g==0)&(b==1))|((g==3)&(b==0))).mean(),outer=((g==0)|(g==3)).mean(),trk=(q.nok>=1).mean(),inw=(q.tp<q.tw).mean()))
O=pd.DataFrame(O); O.to_csv('gline_table.csv',index=False); print(O.round(4).to_string())
