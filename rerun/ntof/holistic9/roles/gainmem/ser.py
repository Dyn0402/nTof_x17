"""one gain value per time bin (own iterative position map with the time bins taken out). -> ser_off.csv (muons, beam off), ser_on.csv (12B electrons, beam on), 5 and 10 min"""
import pandas as pd,numpy as np
t=pd.read_parquet('g.parquet'); t=t[np.isfinite(t.l)&~t.run.isin([79])]
def fit(d,cols,it=6,shr=10):
    maps={c:None for c in cols}; r=d.l.values.copy(); adj={c:np.zeros(len(d)) for c in cols}
    for _ in range(it):
        base=d.l.values-sum(adj.values()); g=pd.Series(base).groupby(d.b.values).transform('median').values
        for c in cols:
            x=d.l.values-g-sum(v for k,v in adj.items() if k!=c); q=pd.Series(x).groupby(d[c].values).agg(['median','size']); m=q['median']*q['size']/(q['size']+shr); m-=np.average(m,weights=q['size']); adj[c]=pd.Series(d[c].values).map(m).values; maps[c]=m
    return d.l.values-sum(adj.values()),maps
rows=[]; tr=[]
for smp in ('off','on'):
    for a in 'ACD':
        d=t[t.arm==a]
        if smp=='off': d=d[d.cos&(d['last']>90)&(d.next>90)]
        else: d=d[~d.cos&(d.t_since_flash_ns>26e6)&(d.dca_source_mm<40)]
        d=d.copy(); w=600; d['b']=(d.u//w).astype(int); cs=20 if smp=='off' else 10
        d['c']=((d.x_local+200)//cs).astype(int)*100+((d.y_local+200)//cs).astype(int); d['ta']=np.minimum((d['at']/.05).astype(int),12)
        # map only from data with >300 s blocks; mesh lines etc are smoothed
        r,mp=fit(d,['c','ta']); d['r']=r-np.median(r); s=(np.quantile(d.r,.84)-np.quantile(d.r,.16))/2; print(smp,a,len(d),'width',round(s,3),'offset',round(np.median(r),3))
        d['smp']=smp; tr.append(d[['run','arm','smp','u','last','next','r','l','x_local','y_local','at','intensity_e10','t_since_flash_ns','point_like','low_charge','x_n_strips','y_n_strips','tag']])
        for w in (300,600):
            g=d.groupby((d.u//w).astype(int)); q=g.r.quantile([.16,.25,.5,.75,.84]).unstack(); q['n']=g.size(); q['u']=g.u.mean(); q['last']=g['last'].median(); q['run']=g.run.first(); q['e']=1.25*s/np.sqrt(q.n)*1.08; q['arm']=a; q['smp']=smp; q['w']=w; rows.append(q.reset_index(names='b'))
R=pd.concat(rows); R.columns=[str(c) for c in R.columns]; R.to_csv('ser.csv',index=False); pd.concat(tr).to_parquet('r.parquet')
