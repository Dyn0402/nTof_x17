"""offcomp.py -- data / Geant4 room run against time for A + C: own-arm triggers (captures), capsule-peak tracks, other tracks (|px| < 150 mm data window -> room dca/x cut the same) -> offcomp.csv"""
from rates import *
P=pd.read_csv('peak.csv'); REC=dict(A=.895,C=.842); T=pd.read_csv('trig.csv'); d=pd.read_parquet('room_clu.parquet'); d['wt']=d.w*d.trig; d['cap']=d.name.fillna('').str.startswith('He3Cap'); 
d=d[d.kind!=3]; k=(d.ntr>0)&(d.tu.abs()<.5)&(d.tv.abs()<.5); s=np.array([0,0,0,0]); X=d.u-(d.w*0+239.6)*d.tu; d['x0']=X; O=[]
for a,i in (('A',2),('C',3)): print(a,'median x0 of capsule tracks',np.median(d.x0[k&d.cap&(d.arm==i)]).round(1))
for lo,hi in ((3,5),(5,8),(8,10),(10,12),(12,14),(14,16),(16,20),(20,25)):
    m=d.ms.between(lo,hi); r=dict(lo=lo,hi=hi)
    for a,i in (('A',2),('C',3)):
        q=P[(P.arm==a)&(P.cls==('par' if hi<=8 else 'both'))&(P.lo>=lo)&(P.hi<=hi)]; r['caps_'+a]=q.caps.sum()/REC[a]; r['off_'+a]=(q.total.sum()-q.caps.sum())/REC[a]; r['pred_'+a]=q.pred.sum()/REC[a]; r['ecaps_'+a]=(q.err**2).sum()**.5/REC[a]
    for arms,n in (((2,3),'AC'),((0,1,2,3),'all/2')):
        u=m&d.arm.isin(arms); f=2/len(arms); mm=lambda z:(z.wt.sum()*f,(z.wt**2).sum()**.5*f); med=d.arm.map({j:np.median(d.x0[k&d.cap&(d.arm==j)]) for j in range(4)}); inx=(d.x0-med).abs()<150
        for nm,c in (('caps',k&d.cap&inx),('off',k&~d.cap&inx),('trig',d.trig>0)): r[f'g4_{nm}_{n}'],r[f'e_{nm}_{n}']=mm(d[u&c])
    z=T[(T.lo>=lo)&(T.hi<=hi)&(T.cls=='par')]; r['trig_AC']=((z.cap)*(z.hi-z.lo)).sum() if lo>=8 else np.nan; O.append(r)
O=pd.DataFrame(O); L_=pd.read_csv('rates.csv').query("half=='all' and sel=='pt'"); PR={(a,c):pd.read_csv('den.csv').query('arm==@a and cls==@c').drop_duplicates('odd').protons.sum() for a in 'AC' for c in ('ded','par')}
def lt(lo,hi):
    t=0
    for a in 'AC':
        q=L_[(L_.arm==a)&(L_.lo>=lo)&(L_.hi<=hi)]; W={c:PR[a,c]/(PR[a,'ded']+PR[a,'par']) for c in ('ded','par')}; W=dict(ded=0,par=1) if hi<=8 else W; t+=(q.late*(q.hi-q.lo)*q.cls.map(W)).sum()/REC[a]
    return t
O['late']=[lt(r.lo,r.hi) for r in O.itertuples()]; O['caps']=O.caps_A+O.caps_C; O['off']=O.off_A+O.off_C; O['pred']=O.pred_A+O.pred_C; O.to_csv('offcomp.csv',index=False)
for r in O.itertuples(): 
    g=O.loc[r.Index]; print(f"{r.lo}-{r.hi} ms A+C: capsule data {r.caps:.2f} pred {r.pred:.2f} room {g['g4_caps_AC']:.2f}+-{g['e_caps_AC']:.2f} ({g['g4_caps_all/2']:.2f}+-{g['e_caps_all/2']:.2f}) ratio {r.caps/r.pred:.2f} | off data {r.off:.2f} room {g['g4_off_AC']:.2f}+-{g['e_off_AC']:.2f} ({g['g4_off_all/2']:.2f}+-{g['e_off_all/2']:.2f}) ratio {r.off/g['g4_off_all/2']:.2f} | trig {g['trig_AC']:.2f} room {g['g4_trig_AC']:.2f}+-{g['e_trig_AC']:.2f}")
