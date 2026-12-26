"""clean.py -- share of false (non-pointing) tracks of B by class with simple cuts, against A and C with the same geometry cut |tan|<0.5 (their gate); test half; also pointing yield per own trigger -> clean.csv"""
import numpy as np,pandas as pd
C=['tag','ev','test','ms','v','c','miss','tx','ty','x_local','y_local','coinc_B','wall_B','x_q_sum','y_q_sum','x_t0','y_t0','x_q_u50','y_q_u50','x_dchi2','y_dchi2','x_tan_err','ti']
b=pd.read_parquet('cache/bc.parquet',columns=C,filters=[('coinc_B','==',True),('ms','>=',12)]); bal=abs(np.log(b.x_q_sum.clip(1)/b.y_q_sum.clip(1))); acc=(b.tx.abs()<.5)&(b.ty.abs()<.5); clean=acc&(bal<.7)&(np.minimum(b.x_dchi2,b.y_dchi2)>400)&(b.ti==0)
E=pd.read_parquet('perf.csv').shape if False else pd.read_csv('perf.csv'); R=[]; NM=['V: < 3','V: 3-5','IV: 5-8','III: 8-14','II: 14-24','I: > 24']
for nm,(lo,hi) in dict(mid=(12,25),late=(25,76)).items():
    for c in range(5,-1,-1):
        g=b.test&(b.c==c)&(b.ms>=lo)&(b.ms<hi); n=E[(E.cls==NM[c])&(E.time==nm)].trig.iloc[0]
        for lab,k in (('all',g),('|tan|<.5',g&acc),('clean',g&clean)): q=b[k]; R.append(dict(time=nm,cls=NM[c],cut=lab,n=len(q),per_trig=len(q)/n,point40=(q.miss.abs()<40).mean(),far60=(q.miss.abs()>60).mean(),yield40=(q.miss.abs()<40).sum()/n))
for a,w in (('A',5),('C',28)):
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['ms','x_local','tanx','tany',f'coinc_{a}'],filters=[('ms','>=',12),('run','>=',84)]); d=d[d[f'coinc_{a}']&(d.tanx.abs()<.5)&(d.tany.abs()<.5)]
    for nm,(lo,hi) in dict(mid=(12,25),late=(25,76)).items(): g=d[(d.ms>=lo)&(d.ms<hi)]; m=((g.x_local-w-239.3*g.tanx)/np.hypot(1,g.tanx)).abs(); R.append(dict(time=nm,cls=a,cut='gated',n=len(g),point40=(m<40).mean(),far60=(m>60).mean()))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('clean.csv',index=False)
