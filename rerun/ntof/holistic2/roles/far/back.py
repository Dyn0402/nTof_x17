"""back.py -- where do the far tracks come from?  Own-trigger late tracks of A (C), line extended back to the opposite chamber (gas entry plane) and to its wall.  Lines inside |x|,|y| < 140 mm there: is there a gated track in the opposite chamber, and a wall signal?  With the direction (dirn residual) the classes separate into inward / outward. -> back.csv"""
import numpy as np,pandas as pd
F={a:pd.read_parquet(f'cache/far_{a}.parquet') if False else pd.read_parquet(f'../../holistic/tracks/cache/far_{a}.parquet',columns=['tag','ev','ms','cosmic','p0_x','p0_y','p0_z','x_local','y_local']).query('cosmic==False and ms>24.9') for a in 'AC'}
R=[]; HW={'A':239.6,'C':-239.6}
for a,o in (('A','C'),('C','A')):
    d=pd.read_parquet(f'cache/base_{a}.parquet'); d=d[d.own&(d.ms<74)]; r=pd.read_parquet(f'cache/dir_{a}.parquet').drop_duplicates(['tag','event_id']); d=d.merge(r,on=['tag','event_id'],how='left')
    k=(HW[o]-d.p0_z)/d.d_z; d['xo']=d.p0_x+k*d.d_x; d['yo']=d.p0_y+k*d.d_y; off={'A':-np.median(F['A'].p0_x),'C':-np.median(F['C'].p0_x)}
    c=[F[o].p0_x.quantile(q) for q in(.0005,.9995)]; mid=np.mean(c); z=F[o].drop_duplicates(['tag','ev']).set_index(['tag','ev']); j=z.reindex(pd.MultiIndex.from_frame(d[['tag','event_id']])); d['dx']=j.p0_x.to_numpy()-d.xo.to_numpy(); d['dy']=j.p0_y.to_numpy()-d.yo.to_numpy(); d['trk']=(d.dx.abs()<120)&(d.dy.abs()<120); d['wal']=d.owmv>15
    ins=((d.xo-mid).abs()<140)&(d.yo.abs()<140); print(a,'opposite x range',np.round(c),'inside',ins.mean().round(3))
    for nm,k in (('near |s|<30',d.s.abs()<30),('60-100',d.s.abs().between(60,100)),('100-160',d.s.abs().between(100,160)),('>160',d.s.abs()>160)):
        q=d[k]; i=ins[k]; n=i.sum(); t=(q.trk&i); w=(q.wal&i); row=dict(arm=a,cls=nm,n=len(q),inside=i.mean(),n_in=n,trk=t.sum()/n,wall=w.sum()/n,both=(t&w).sum()/n,trk_nowall=(t&~w).sum()/n,wall_notrk=(w&~t).sum()/n)
        for l,s in (('trk_nowall',t&~w),('wall_notrk',w&~t),('both',t&w),('none_in',i&~t&~w),('outside',~i)): row['r_'+l]=q.r[s].mean(); row['n_'+l]=s.sum(); row['er_'+l]=q.r[s].std()/max(s.sum(),1)**.5
        R.append(row)
R=pd.DataFrame(R); print(R[[c for c in R if c[:2] not in('r_','er','n_')or c=='n_in']].round(4).to_string()); print(R[['arm','cls']+[c for c in R if c[:2]=='r_' or c[:2]=='er' or c[:2]=='n_']].round(3).to_string()); R.to_csv('back.csv',index=False)
