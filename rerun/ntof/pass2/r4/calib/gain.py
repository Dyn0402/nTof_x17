"""gain.py -- gain per acquisition and 8 mm position map, A, C, D.  Sample: late (>= 25 ms), own trigger, one gated track, not low-charge, not point-like, hv ok.
Even runs make the map, odd runs test it (width of ln q/sec), then the map for use is made of all runs for D; for A and C the maps of `dedx` are kept (cross-checked here).
Acquisitions with < 80 tracks: interpolated in time between neighbours (src 2).  -> cal/gain_tag.csv, cal/gainmap_D.csv, gain_test.csv"""
import pandas as pd,numpy as np,glob
import trackcols as TC
C=['tag','arm','x_local','y_local','tanx','tany','x_q_sum','y_q_sum','t_since_flash_ns','low_charge','b_box','own','nt','x_f','y_f','t_wall','key']
D=pd.concat([pd.read_parquet(f,columns=C,filters=[('own','==',True),('nt','==',1),('t_since_flash_ns','>=',25e6)]).astype({'tag':str,'arm':str,'key':str}) for f in sorted(glob.glob('cache/late/*stat*.parquet'))],ignore_index=True)
D=D[D.arm.isin(list('ACD'))&~D.low_charge&~D.b_box&(np.fmin(D.x_f,D.y_f)<.85)]; D['run']=D.key.str.split('_').str[1].astype(int); D['l']=np.log((D.x_q_sum+D.y_q_sum)/np.sqrt(1+D.tanx**2+D.tany**2)); D=D[np.isfinite(D.l)]; D['c']=((D.x_local+200)//8).astype(int)*100+((D.y_local+200)//8).astype(int); print(D.groupby('arm').size().to_dict())
F=pd.read_csv('cal/gain_flash.csv'); s=lambda x:(np.quantile(x,.84)-np.quantile(x,.16))/2; out=[]; G=[]
def fit(d,it=4,shrink=15):
    m=pd.Series(0.,index=np.unique(d.c)); 
    for _ in range(it):
        r=d.l-d.c.map(m); g=r.groupby(d.tag).median(); r=d.l-d.tag.map(g); q=r.groupby(d.c).agg(['median','size']); m=q['median']*q['size']/(q['size']+shrink); 
        w=q['size']; m=m-np.average(m,weights=w)
    return m
for a in 'ACD':
    d=D[(D.arm==a)&TC.hv_ok(D.t_wall,a)].copy(); f=F[(F.arm=='A' if a=='D' else F.arm==a)&(F.ms>=8)].sort_values('ms'); d['l']-=np.interp(d.t_since_flash_ns/1e6,f.ms,f.dg)
    ev=d[d.run%4//2==0] if 0 else d[d.key.map({k:i%2 for i,k in enumerate(sorted(d.key.unique()))})==0]; od=d.drop(ev.index)
    old=pd.read_csv(f'../../holistic/dedx/gainmap_{a}.csv').set_index('c').iloc[:,0]; me=fit(ev); mo=fit(od); al=fit(d)
    def wid(e,m): r=e.l-e.c.map(m).fillna(0); r=r-r.groupby(e.tag).transform('median'); return r
    k=me.index.intersection(mo.index); n=od.groupby('c').size().reindex(k).fillna(0); kk=k[n>100]; 
    for nm,m in (('none',pd.Series(0.,index=[0])),('dedx map',old),('own map, other half',me)): r=wid(od,m); out.append(dict(arm=a,map=nm,n=len(r),s68=s(r),above2=(r>np.log(2)).mean(),above3=(r>np.log(3)).mean(),below_half=(r<-np.log(2)).mean()))
    print(a,'map spread s68 %.3f, range %.2f..%.2f; even-odd difference s68 %.3f; against dedx s68 %.3f, median %.3f'%(s(al[kk]),al[kk].min(),al[kk].max(),s((me-mo)[kk]),s((al-old)[kk].dropna()),(al-old)[kk].median()))
    use=al if a=='D' else old
    if a=='D': al.rename('g').rename_axis('c').to_csv('cal/gainmap_D.csv')
    r=d.l-d.c.map(use).fillna(0); t=r.groupby(d.tag).agg(['median','size']); t['t']=d.groupby('tag').t_wall.median(); t['arm']=a; t=t.rename(columns={'median':'g','size':'n'}).reset_index(); G.append(t)
print(pd.DataFrame(out).round(4).to_string()); pd.DataFrame(out).to_csv('gain_test.csv',index=False)
# every production acquisition gets a value
T=pd.concat([pd.read_parquet(f,columns=['tag','t_wall']).astype({'tag':str}).groupby('tag').t_wall.median() for f in glob.glob('triggers/*.parquet')]).groupby(level=0).median(); O=[]
E=pd.read_csv('../../holistic/dedx/gain_env.csv')
for g in G:
    a=g.arm.iloc[0]; h=g[g.n>=80].sort_values('t'); x=pd.DataFrame(dict(tag=T.index,t=T.to_numpy())); x['arm']=a; x=x.merge(h[['tag','g','n']],on='tag',how='left'); x['src']=np.where(x.g.notna(),1,2); x['n']=x.n.fillna(0).astype(int)
    v=np.interp(x.t,h.t,h.g.rolling(5,center=True,min_periods=1).median()); x['g']=x.g.fillna(pd.Series(v,index=x.index)); O.append(x); e=E[E.arm==a].set_index('tag').g; q=(h.set_index('tag').g-e).dropna(); print(a,'acquisitions',len(x),'interpolated',(x.src==2).sum(),'| against dedx: median %.4f s68 %.4f'%(q.median(),s(q)))
O=pd.concat(O); O['g']=O.g.round(5); O[['tag','arm','g','n','src']].to_csv('cal/gain_tag.csv',index=False)
f=F[F.arm!='D']; m=f[f.ms>=8].groupby('ms')[['n','dg','e']].mean().reset_index(); m['arm']='D'; pd.concat([f,m]).to_csv('cal/gain_flash.csv',index=False)
