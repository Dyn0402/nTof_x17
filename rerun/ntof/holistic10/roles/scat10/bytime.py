"""narrow-sample pairs and wall hits per trigger (<20 mm) by time after the flash, by period, second arm"""
import numpy as np,pandas as pd
R9='../../holistic9/refpair9/'; t=pd.read_parquet(R9+'trig.parquet'); t=t[t.c<20]; s=pd.read_parquet('narrow.parquet'); from scipy.stats import chi2
N=pd.concat([pd.read_parquet(R9+f'wn_{i}.parquet') for i in range(4)]); N=N[N.y1.notna()&(N.c<20)]; w=pd.concat([pd.read_parquet(R9+f'wh_{i}.parquet') for i in range(4)]); z0=dict(AB=22.,AD=10.,BC=-8.5,CD=-6.); w=w[~(w.arm1+w.arm2).isin(['AC','CA','BD','DB'])&(w.c<20)&(w.mv>12)]; w['l']=[y-x+(z0[a+b] if a<b else -z0[b+a]) for x,y,a,b in zip(w.y1,w.y,w.arm1,w.arm2)]
TB=[(26,30),(30,45),(45,76)]
for q in (t,s,N,w): q['rn']=q.run.str.split('_').str[1].astype(int)
def rep(lab,cls):
    for a in 'ABCD':
        u=list('BD' if a in 'AC' else 'AC'); r=[]
        for nm,k in cls:
            n=(t.arm.isin(u)&k(t)).sum(); d=((s.arm2==a)&k(s)).sum(); nw=(N.arm1.isin(u)&k(N)).sum(); x=w[(w.arm2==a)&k(w)]; b=(x.l.abs()<6).sum()-x.l.abs().between(100,900).sum()*12/1600; r.append((nm,n,d,1e5*d/n,1e5*d**.5/n,nw,b,1e5*b/nw,1e5*b**.5/nw))
        for j,nm in ((2,'tracks'),(6,'walls')):
            d=np.array([x[j] for x in r],float); n=np.array([x[1 if j==2 else 5] for x in r],float); e=d.sum()*n/n.sum(); c=((d-e)**2/e).sum(); print(lab,a,nm,[f'{x[0]} {x[j]:.0f} -> {x[3 if j==2 else 7]:.1f}+-{x[4 if j==2 else 8]:.1f}e-5' for x in r],'flat p %.2f'%chi2.sf(c,len(d)-1))
rep('ms',[(f'{a}-{b}',lambda q,a=a,b=b:(q.ms>=a)&(q.ms<b)) for a,b in TB])
rep('run',[(f'{a}-{b}',lambda q,a=a,b=b:(q.rn>=a)&(q.rn<b)) for a,b in ((84,105),(105,125),(125,145),(145,170))])
print('data wall groups of D hits',[(a,np.bincount(w[(w.arm2==a)&(w.l.abs()<6)].g.astype(int),minlength=4).tolist()) for a in 'ABCD'])
for a in 'ABCD': x=w[(w.arm2==a)&(w.l.abs()<6)]; print(a,'mV hist 12,20,35,50,75,100,150,inf',np.histogram(x.mv,[12,20,35,50,75,100,150,1e9])[0].tolist())
