import glob,pandas as pd,numpy as np
D='/media/ucla/work/ntof_pass2/holistic/early/sim/'
d=pd.concat([pd.read_csv(f,header=None,names=['arm','g0','g1','g2','g3','p0','p1','E','t','vol','proc','first']) for f in glob.glob(D+'s3he_*_nsingles.csv')]); d=d[(d.t>=1.0079)&(d.t<20.2771)]
H=lambda q:((q[['p0','p1']]>1)&(q[['p0','p1']]<1.75)).sum(1); d['H']=H(d); w=5.162e6/9e6; A=d.groupby('vol').H.sum()
from ana import clu; N=[]; 
import sys
e=pd.concat([clu(f'sim/{t}_clu.root') for t in sys.argv[1:]]); e=e[(e.ms>=1.0079)&(e.ms<20.2771)]; e['H']=H(e); print('kinds',e.groupby('kind').H.sum().to_dict(),'proc',d.groupby('proc').H.sum().to_dict())
V=pd.read_csv(f'sim/{sys.argv[1]}_vols.csv',header=None,keep_default_na=False); V=V[pd.to_numeric(V[0],errors='coerce').notna()]; e['vol']=e.vol.astype(int).map(dict(zip(V[0].astype(int),V[1]))).fillna('?')
v=5.162e6/1.5e6/len(sys.argv[1:]); B=e.groupby('vol').H.sum(); T=pd.DataFrame(dict(old=A*w,eo=A**.5*w,new=B*v,en=B**.5*v)).fillna(0).sort_values('old',ascending=False); print(T.head(18).round(1)); print(T.sum())
print(d.head(0).columns.tolist(), len(glob.glob(D+'s3he_*_nsingles.csv')))
