"""Q5: gas gain against time.  Per acquisition tag: median of ln(q/sec) - gain map, >= 25 ms single own-arm-triggered tracks (beam); D with its own map.  Correlated with station pressure, temperature (MeteoSwiss Geneva), water vapour.
Also gain against time since flash (after the per-tag correction)."""
import pandas as pd,numpy as np
K=['run','subrun','tag','event_id','arm','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','t_since_flash_ns','low_charge','b_box','cosmic','nt','coinc_this_arm','v_t','x_q_uend']
T=pd.read_parquet('trk.parquet',columns=K,filters=[('nt','==',1)]); T=T[(T.low_charge!=1)&(T.b_box!=1)]
T['l']=np.log((T.x_q_sum+T.y_q_sum)/np.sqrt(1+T.tanx**2+T.tany**2)); T['lr']=np.log(T.x_q_sum/T.y_q_sum); T=T[np.isfinite(T.l)&np.isfinite(T.lr)]
T['c']=((T.x_local+200)//8).astype(int)*100+((T.y_local+200)//8).astype(int); T['ms']=T.t_since_flash_ns/1e6; out=[];res=[]; G={}
for a in 'ACD':
    d=T[T.arm==a]; b=d[(~d.cosmic)&(d.ms>25)&(d.coinc_this_arm==1)].copy(); g=b.groupby('c').l.agg(['median','size']); gm=(g['median']-b.l.median())*g['size']/(g['size']+15)
    if a=='D': gm.to_csv('gainmap_D.csv')
    d=d.assign(l2=d.l-d.c.map(gm).fillna(0)); b=d[(~d.cosmic)&(d.ms>25)&(d.coinc_this_arm==1)]
    t=b.groupby(['run','subrun','tag']).agg(n=('l2','size'),g=('l2','median'),v=('v_t','median'),lr=('lr','median')).reset_index(); t=t[t.n>80]; t['arm']=a; res.append(t)
    cc=d[d.cosmic].groupby(['run','subrun','tag']).agg(n=('l2','size'),g=('l2','median')).reset_index(); cc['arm']=a+'cos'; res.append(cc[cc.n>80])
    e=d[(~d.cosmic)&(d.coinc_this_arm==1)].merge(t[['tag','g']],on='tag'); e['r']=e.l2-e.g
    for lo,hi in ((2,4),(4,5),(5,6),(6,7),(7,8),(8,9),(9,10),(10,12),(12,14),(14,17),(17,20),(20,25),(25,30),(30,40),(40,50),(50,60),(60,75)):
        x=e[e.ms.between(lo,hi)]
        if len(x)>100: out.append(dict(arm=a,ms=(lo+hi)/2,n=len(x),dg=x.r.median(),e=1.25*x.r.std()/np.sqrt(len(x)),lr=x.lr.median(),f2=(x.r>np.log(2)).mean(),f3=(x.r>np.log(3)).mean(),f5=(x.r>np.log(5)).mean(),f10=(x.r>np.log(10)).mean(),flow=(x.r<np.log(.5)).mean()))
R=pd.concat(res); R.to_csv('gain_per_tag.csv',index=False); F=pd.DataFrame(out); F.to_csv('gain_flash.csv',index=False); print(F.round(4).to_string())
