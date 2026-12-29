"""late_lists.py -- independent check of the late P: early's pair lists (one flash time per bunch) and ref3's singles, production 224570/224640, 45-79 ms and 32-79 ms, 3-9 MeV per bar. Bar singles, not one per arm. -> late_lists.csv"""
import os,sys; import numpy as np,pandas as pd
src=open('/media/ucla/work/ntof_pass2/holistic4/pwall/early.py').read(); src=src[:src.index("R=[]\nfor W in")]; src=src.replace("((E>3)&(E<8)).sum()","((E>3)&(E<HI)).sum()"); HI=9.; exec(src); o=[]
def singr(b,lo,hi,t0,t1,r=224570):
    z=np.load(f'../ref3/room2/r_{r}.npz'); TE,AE=z['TE'],z['AE']; u,v=np.searchsorted(TE,[t0,t1]); return np.diff(np.interp(mv(np.array([lo,hi]),g('prod',b)*P.k[b],P.c[b]*GN['prod',b]),AE,np.r_[0,np.cumsum(z['H_'+b][u:v].sum(0))]))[0]/float(z['Q_'+b[0]]),TE[u],TE[v]
for t0,t1 in((32.,79.),(45.,79.)):
    for W in(12,40):
        T_=[0,0,0]
        for b in BARS: n,a0,a1=singr(b,3.,HI,t0,t1); p,e,c=pairsW('prod',b,a0,a1,W); T_[0]+=p[0]; T_[1]+=n; T_[2]+=e[0]; o.append(dict(t=f'{t0}-{t1}',W=W,bar=b,P=p[0]/n,e=e[0]**.5/n))
        o.append(dict(t=f'{t0}-{t1}',W=W,bar='all',P=T_[0]/T_[1],e=T_[2]**.5/T_[1]))
o=pd.DataFrame(o); o.to_csv(OUT+'late_lists.csv',index=False); print(o.pivot_table(index='bar',columns=['t','W'],values='P').round(3).to_string()); print(o[o.bar=='all'])
