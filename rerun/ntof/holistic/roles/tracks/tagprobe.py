"""tagprobe.py -- chamber efficiency by tag and probe: a gated track in A whose line crosses C's plastics, with C's own wall AND plastic fired in time -> does C have a gated track within 60 mm of the line?  And A <- C.  Against time since flash.
The particle has crossed C whatever its origin, so this measures the chamber and not the source of the triggers.  The accidental share (C fired by another particle) is measured with lines that miss C's plastics by > 60 mm... not possible within |tan| < 0.5, so
the probability of a non-collinear C track is listed instead."""
import numpy as np,pandas as pd
F={a:pd.read_parquet(f'cache/far_{a}.parquet',columns=['tag','ev','ms','cosmic','s','p0_x','p0_y','p0_z','d_x','d_y','d_z','run']) for a in 'AC'}
G=pd.read_parquet('cache/trg.parquet',columns=['run','tag','eventId','wall_A','wall_C','plastic_A','plastic_C','coinc_A','coinc_C']).rename(columns={'eventId':'ev'}); Z={'A':239.6,'C':-239.6}; rows=[]
e=[4,6,8,10,12,14,16,18,20,25,30,40,50,76]
for t,p in (('A','C'),('C','A')):
    d=F[t]; d=d[~d.cosmic&(d.run>=84)&(d.ms>=4)]; k=(Z[p]-d.p0_z)/d.d_z; x,y=d.p0_x+k*d.d_x,d.p0_y+k*d.d_y; k2=(Z[p]*(204.5+218)/239.6-d.p0_z)/d.d_z; x2,y2=d.p0_x+k2*d.d_x,d.p0_y+k2*d.d_y
    d=d.assign(x=x,y=y)[(x.abs()<150)&(y.abs()<140)&(x2.abs()<180)&(y2.abs()<130)&(d.s.abs()>40)]
    if p=='C': d=d[~d.x.between(-45,0)] if False else d
    d=d.merge(G[G['coinc_'+p].fillna(False).astype(bool)][['tag','ev']],on=['tag','ev'])
    q=F[p][['tag','ev','p0_x','p0_y']].merge(d[['tag','ev','x','y','ms']],on=['tag','ev']); q['near']=np.hypot(q.p0_x-q.x,q.p0_y-q.y)<70; h=q[q.near].drop_duplicates(['tag','ev']); o=q.groupby(['tag','ev']).near.max(); d=d.drop_duplicates(['tag','ev']); key=pd.MultiIndex.from_frame(d[['tag','ev']]); d['hit']=key.isin(pd.MultiIndex.from_frame(h[['tag','ev']])); d['other']=key.isin(o[~o].index)
    for lo,hi in zip(e,e[1:]):
        g=d[(d.ms>=lo)&(d.ms<hi)]; f=g.hit.mean(); rows.append(dict(probe=p,t0=lo,t1=hi,n=len(g),eff=f,err=(f*(1-f)/max(len(g),1))**.5,other_track=g.other.mean()))
R=pd.DataFrame(rows); R.to_csv('tagprobe.csv',index=False); print(R.round(3).to_string())
