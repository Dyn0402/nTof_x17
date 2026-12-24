import numpy as np,pandas as pd,itertools,sys
from load import leptons
L=leptons(); print(len(L), L.event.max())
def r2(T,by='pairs'):
    n=T.groupby(['arm','eid']).size(); N=len(n); k=(n*(n-1)//2).sum() if by=='pairs' else (n>=2).sum(); return k,N,k/N,np.sqrt(k)/N
def show(lab,T):
    for nm,arms in (('A',[2]),('C',[3]),('all4',[0,1,2,3])):
        t=T[T.arm.isin(arms)]; a=r2(t); b=r2(t,'ev'); print(f'{lab:44s}{nm:5s} N1={a[1]:7d} pairs={a[0]:6d} {100*a[2]:.2f}+-{100*a[3]:.2f}%  events>=2 {100*b[2]:.2f}%')
base=lambda span=20,tm=.5:(L.span>=span)&(L.tu.abs()<tm)&(L.tv.abs()<tm)
t=L.trig_arms>0; own=((L.trig_arms.to_numpy()>>L.arm.to_numpy())&1)>0
show('baseline trig',L[base()&t]); show('no trigger',L[base()]); show('own-arm trig',L[base()&own]); show('other-arm only',L[base()&t&~own])
for s in (5,10,15,24): show(f'span>={s}',L[base(s)&t])
for m in (.3,.6,1,3): show(f'|tan|<{m}',L[base(20,m)&t])
show('outward only',L[base()&t&(L.dw>0)]); show('no eIoni',L[base()&t&(L.op!='eIoni')]); show('outward, no eIoni',L[base()&t&(L.dw>0)&(L.op!='eIoni')])
for c in L.cap.unique(): show('cap='+c,L[base()&t&(L.cap==c)])
capv=['He3Gas','He3Cap_Al','He3Cap_CFRP']
B=L[base()&t]; print(B.assign(ov=B.ov.where(B.ov.isin(B.ov.value_counts().index[:12]),'rest')).groupby(['cap','op','ov']).size().sort_values(ascending=False).head(30))
P=[]
for (a,e),g in B.groupby(['arm','eid']):
    if len(g)>1:
        for x,y in itertools.combinations(g.itertuples(),2):
            one=x.op=='conv' and y.op=='conv' and x.parent==y.parent
            delta=(x.op=='eIoni' and x.parent==y.track) or (y.op=='eIoni' and y.parent==x.track)
            cls='e+e-' if one else 'delta' if delta else 'eIoni other' if 'eIoni' in (x.op,y.op) else 'two gammas/other' if x.parent!=y.parent else 'two e- one gamma'
            wm=20; d=max(abs(x.u0+x.tu*(wm-x.w0)-y.u0-y.tu*(wm-y.w0)),abs(x.v0+x.tv*(wm-x.w0)-y.v0-y.tv*(wm-y.w0)))
            P.append(dict(arm=a,cls=cls,cap=x.cap,ov=x.ov,gE=x.gamma_E,d=d,in1=x.dw<0,in2=y.dw<0,ke1=x.ke0,ke2=y.ke0,eid=e,part=x.particle+y.particle,oy=x.oy))
P=pd.DataFrame(P); P.to_parquet('pairs_trig_all4.parquet'); print(len(P)); print(P.cls.value_counts(normalize=True)); print(P.groupby(['cls','cap']).size())
q=P[P.cls=='e+e-']; print(q.ov.value_counts(normalize=True).head(12)); print('gE',np.histogram(q.gE,[1,2,3,4,5,6,7,7.6,7.8,12])); print('sep',P.groupby('cls').d.describe()); print('inward either',P.assign(i=P.in1|P.in2).groupby('cls').i.mean())
