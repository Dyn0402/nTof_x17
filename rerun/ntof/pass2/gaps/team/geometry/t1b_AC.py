"""same free-alignment regression for A and C on A-C lines (reference behaviour of good chambers)."""
from bdlib import *
import json,pyarrow.parquet as pq
f=W/'ntof_pass2/d239/lines/lines.parquet'; names=pq.read_schema(f).names; print(names)
L=pd.read_parquet(f); L['r']=L.run.astype(str).str.replace('run_','').astype(int); L=L[L.r.isin([149,103,133])]
vt=pd.read_parquet(W/'ntof_pass1/vt/vt_smooth.parquet'); rows=[]
for arm in 'AC':
    a=arm.lower(); kw=json.load(open(W/f'ntof_pass1/bundles/pf/{arm}_E2_cos/bundle.json'))['kw']; v=vt[vt.arm==arm].set_index(['run','subrun','tag']); out=[]
    for (r,s,t),g in L.groupby(['r','subrun','tag']):
        fn=W/f'ntof_pass1/vt_npz/run_{r}/{s}/vt_run_{r}_{s}_{t}_{arm}.npz'
        if not fn.exists() or (r,s,t) not in v.index: continue
        z=np.load(fn); d=pd.DataFrame({'event_id':z['eid']})
        for p in 'xy':
            for k in ('nsig','ncl','sat','tan_pass'): d[f'{p}_{k}']=z[f'{p}_{k}']
            d[f'w_{p}']=kw[p]*z[f'{p}_tan_pass']*v.loc[(r,s,t)].v_bundle
        d['v_t']=v.loc[(r,s,t)].v_fit; out.append(g.merge(d,on='event_id'))
    T=pd.concat(out,ignore_index=True); T.to_parquet(HERE/f'ac_table_{arm}.parquet')
    for p,g in (('x','x'),('y','y')):
        j=T[f'j{g}'].to_numpy(); ok=good(T,p).to_numpy()&(np.abs(j)<.45); q=T[ok]; j=j[ok]; s=q[f'w_{p}'].to_numpy()/q.v_t.to_numpy()/np.mean(1/q.v_t); s*=np.sign(np.corrcoef(s,j)[0,1]); one=np.ones(len(q))
        b,e,_,sg=boot(np.c_[j,one],s,30); b3,e3,_,_=boot(np.c_[j,one,j**2,j**3],s,30); o='c' if arm=='A' else 'a'
        u,uo=q[f'p0_{g}_{a}'].to_numpy(),q[f'p0_{g}_{o}'].to_numpy(); sgn=np.sign(np.corrcoef(u-uo,s)[0,1])/479.2; b2,e2,_,_=boot(np.c_[u*sgn,-uo*sgn,one],s,30)
        rows.append(dict(arm=arm,view=p,n=len(q),v=b[0],v_e=e[0],sig=sg/b[0],off=b[1]/b[0],v_self=b2[0],v_other=b2[1],vtilt=b3[0],q3=b3[3]/b3[0],q3e=e3[3]/b3[0]))
        for lab,c in (('u<0',q[f'x_local_{a}']<0),('u>0',q[f'x_local_{a}']>0)):
            c=c.to_numpy(); b,e,_,sg=boot(np.c_[j,one][c],s[c],30); rows.append(dict(arm=arm,view=p+' '+lab,n=c.sum(),v=b[0],v_e=e[0],sig=sg/b[0],off=b[1]/b[0]))
R=pd.DataFrame(rows); print(R.round(3).to_string(index=False)); R.to_csv(HERE/'t1b_AC.csv',index=False)
