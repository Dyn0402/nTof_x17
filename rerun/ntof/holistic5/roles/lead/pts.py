"""pts.py OUT.csv E0 E1 L0 L1 GROUP tag.. : capture places in one lead group, drawn with the track length, neutrons of E0-E1 eV with v*t in L0-L1 -> library for gam.sh"""
import sys,numpy as np,pandas as pd; from rd import grp,D
o,e0,e1,l0,l1,g=sys.argv[1:7]; X=pd.concat([pd.read_csv(D+f'sim/{t}.pts',on_bad_lines='skip') for t in sys.argv[7:]]); X['g']=X.vol.astype(str).map(grp); X=X.apply(pd.to_numeric,errors='ignore').dropna()
X=X[(X.g==g)&(X.E_eV>float(e0))&(X.E_eV<float(e1))&(X.Leff_m>float(l0))&(X.Leff_m<float(l1))]; r=np.random.default_rng(1); q=X.sample(20000,replace=True,weights=X.len_cm,random_state=1); q.assign(vol='pt')[['vol','x','y','z']].to_csv(o,index=False,header=False,float_format='%.2f')
print(o,'points',len(X),'mean y',round(np.average(X.y,weights=X.len_cm)),'mean r',round(np.average(np.hypot(X.x,X.z),weights=X.len_cm)),'r 16/50/84',np.hypot(q.x,q.z).quantile([.16,.5,.84]).round(0).tolist())
