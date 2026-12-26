"""fitdata.py -- data vector for the source fit, per run half: 12B-like own triggers per arm (cosmics off), crossing classes, single-track far classes in/out relative to all own-trigger tracks.  -> fitdata.csv"""
import numpy as np,pandas as pd
X=pd.read_csv('xdata.csv'); L=pd.read_csv('live.csv'); D=pd.read_csv('dirn.csv').set_index('arm'); T=L.live_s.sum(); OWN={'A':.74,'C':.78,'D':.77}; TC=300.6*633; ow=pd.read_csv('cache/own_trg.csv'); COS=dict(A=5.89,B=5.90,C=5.97,D=5.70); R=[]
N={'exit0_only':('exit',1),'entry0_only':('entry',0),'exit1_only':('exit',0),'entry1_only':('entry',1),'both_01':('both',0),'both_10':('both',1)}
for h in('even','odd'):
    fr=ow[(ow.run//2)%2==(h=='odd')].n.sum()/ow.n.sum()
    for a in 'ABCD': n=ow[(ow.arm==a)&((ow.run//2)%2==(h=='odd'))].n.sum(); c=COS[a]*T*fr*.93; R.append((h,'own_'+a,n-c,np.hypot(n**.5,.08*c)))
    for p in('AC','BD'):
        for k,(c,first) in N.items(): q=X[(X.pair==p)&(X.half==h)&(X.cls==k)]; R.append((h,f'{c}_{p if first==0 else p[::-1]}',q.net.sum(),(q.e**2).sum()**.5))
    for a in 'ACD':
        lo=27 if a=='D' else 25; d=pd.read_parquet(f'cache/base_{a}.parquet',columns=['s','ms','own','run','owmv']); d=d[d.own&d.ms.between(lo,74)&((d.run//2)%2==(h=='odd'))]; o=pd.read_parquet(f'cache/off_trk_{a}.parquet',columns=['s']); t=T*fr*(1 if a!='D' else .965); c=lambda m:m.sum()/TC*t*OWN[a]; tot=len(d)-c(o.s.abs()>=0); s1=d.owmv<8
        for nm,k,ko,ks in(('f60',d.s.abs().between(60,100),o.s.abs().between(60,100),'60-100'),('f100',d.s.abs()>100,o.s.abs()>100,None)):
            n=(k&s1).sum(); co=c(ko)*.93; net=n-co; iw=D.loc[a,ks] if ks else (D.loc[a,'100-160']+D.loc[a,'>160'])/2; sy=.07 if ks is None else .05
            R.append((h,f'{nm}S_{a}',net/tot,np.hypot(n**.5,.08*co)/tot)); R.append((h,f'{nm}S_in_{a}',iw*net/tot,sy*net/tot)); n2=k.sum(); R.append((h,f'{nm}_{a}',(n2-c(ko))/tot,np.hypot(n2**.5,.08*c(ko))/tot))
R=pd.DataFrame(R,columns=['half','obs','val','err']); R.to_csv('fitdata.csv',index=False); print(R.pivot(index='obs',columns='half',values='val').round(4).to_string())
