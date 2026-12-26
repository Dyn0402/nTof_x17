"""recocmp.py -- run_147/stat090_0003: the same events reconstructed with the production bundle (pass-2 table, v 42.6, t0 free) and with a bundle of the right velocity, diffusion and pinned t0; both read with the bunch velocity of the state table. -> recocmp.csv"""
import numpy as np,pandas as pd,os; from v0 import fit
O=pd.read_parquet('cache/state.parquet',columns=['run','sub','bunch','v'],filters=[('run','==',147)]); O=O[O['sub'].astype(str)=='stat090_0003']
E=pd.read_parquet('cache/ev.parquet',filters=[('run','==',147)]); E=E[(E['sub'].astype(str)=='stat090_0003')&E.coinc_B&(E.ms>=12)].merge(O[['bunch','v']],on='bunch'); E['tag']=E.tag.astype(str)
P=pd.read_parquet('cache/trk_B.parquet',filters=[('run','==',147)]); P=P[P['sub'].astype(str)=='stat090_0003']; P['tag']=P.tag.astype(str); m={}
for p in 'xy': m[p]=np.polyfit(P[p+'_p0'],P[p+'_local'],1); r=P[p+'_local']-np.polyval(m[p],P[p+'_p0']); print(p,'local = %.4f p0 + %.2f'%tuple(m[p]),'residual',r.abs().max().round(3))
LIM={p:P['chi2dof_'+p][P[p+'_quality_ok']].max() for p in 'xy'}; print('chi2/dof limits of the pass-2 quality flags',LIM); R=[]   # the flag is relative to the median of a table, so the limits of the full table are applied to every version
def ana(d,lab,c,n):
    d=d[d.x_quality_ok.astype(bool)&d.y_quality_ok.astype(bool)&np.isfinite(d.x_w)&np.isfinite(d.y_w)].sort_values('q',ascending=False).drop_duplicates(['tag','ev']); d=d[(d.xl.abs()<130)&(d.yl.abs()<130)]; o=dict(cls=c,reco=lab,trig=n,good=len(d)/n); o['median_t0']=d.x_t0.median(); d=d.copy()
    for p,k,z,cc in (('x',1,14,1.056),('y',-1,-29,1.045)):
        t=(k*d[p+'_w']*1000/d.v/cc).to_numpy(float); X=((d[p+'l']-z)/239.1).to_numpy(float); f=fit(X,t); rng=np.random.default_rng(0); B=[fit(X[i],t[i])[2] for i in (rng.integers(0,len(X),len(X)) for _ in range(60))]; o.update({f'slope_{p}':f[0],f'es_{p}':f[3],f'core_{p}':f[2],f'ec_{p}':np.std(B)}); 
        if p=='x': o['pt40']=((d.xl-14-239.1*t)/np.hypot(1,t)).abs().lt(40).sum()/n; o['far60']=((d.xl-14-239.1*t)/np.hypot(1,t)).abs().gt(60).mean()
    R.append(o); return d
KEEP={}
for c in ('I','II','III','IV'):
    ev=set(np.loadtxt(f'reco/ev_{c}.txt',dtype=int)); e=E[E.ev.isin(ev)]
    done=[v for v in ('base','new','newplus') if os.path.exists(f'reco/{c}_{v}.meta.json')]
    if not done: continue
    q=P.merge(e[['tag','ev','v']],on=['tag','ev']).assign(xl=lambda d:d.x_local,yl=lambda d:d.y_local,q=lambda d:d.x_q_sum); KEEP[c,'table']=ana(q,'pass-2 table',c,len(e))
    for v in done:
        d=pd.read_parquet(f'reco/{c}_{v}.parquet').rename(columns=dict(event_id='ev',acq_tag='tag')); d['tag']=d.tag.astype(str); d=d.merge(e[['tag','ev','v']],on=['tag','ev']); d['xl']=np.polyval(m['x'],d.x_p0); d['yl']=np.polyval(m['y'],d.y_p0); d['q']=d.x_q_sum
        for p in 'xy': d[p+'_quality_ok']=(d[p+'_chi2']/d[p+'_dof'].clip(1)<=LIM[p])&d[p+'_ok'].fillna(False).astype(bool)
        KEEP[c,v]=ana(d,v,c,len(e))
    for v in done:
        j=KEEP[c,'table'].merge(KEEP[c,v],on=['tag','ev'],suffixes=('','_n')); o=dict(cls=c,reco=f'same events: table | {v}',trig=len(j))
        for s,L in (('','t'),('_n','n')):
            for p,k,z,cc in (('x',1,14,1.056),('y',-1,-29,1.045)): o[f'core_{p}_{L}']=fit(((j[p+'l'+s]-z)/239.1).to_numpy(float),(k*j[p+'_w'+s]*1000/j.v/cc).to_numpy(float))[2]
        print({a:(round(b,4) if isinstance(b,float) else b) for a,b in o.items()},'median |dtan x|',round(float(np.median(abs(j.x_w-j.x_w_n)*1000/j.v)),4))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('recocmp.csv',index=False)
print('paired bootstrap of core(new)/core(table), same events'); import glob,pyarrow.parquet as pq
Q=pd.concat([pq.read_table(f,columns=['tag','event_id','arm','track_id','x_rescued','y_rescued']).to_pandas().query("arm=='B'") for f in ['/media/ucla/work/ntof_pass2/stage3_vt/tracks_run_147_stat090_0003.parquet']]); Q['tag']=Q.tag.astype(str); Q['resc']=Q.x_rescued.fillna(False).astype(bool)|Q.y_rescued.fillna(False).astype(bool)
for c,v in KEEP:
    if v=='table': continue
    j=KEEP[c,'table'].merge(KEEP[c,v],on=['tag','ev'],suffixes=('','_n')); o=[]
    for p,k,z,cc in (('x',1,14,1.056),('y',-1,-29,1.045)):
        X=((j[p+'l']-z)/239.1).to_numpy(float); a=(k*j[p+'_w']*1000/j.v/cc).to_numpy(float); b=(k*j[p+'_w_n']*1000/j.v/cc).to_numpy(float); rng=np.random.default_rng(1); B=[fit(X[i],b[i])[2]/fit(X[i],a[i])[2] for i in (rng.integers(0,len(X),len(X)) for _ in range(300))]; o.append(f'{p} {fit(X,b)[2]/fit(X,a)[2]:.3f}+-{np.std(B):.3f}')
    L=KEEP[c,'table'].merge(KEEP[c,v][['tag','ev']].assign(k=1),on=['tag','ev'],how='left'); L=L[L.k.isna()].merge(Q[['tag','event_id','track_id','resc']],left_on=['tag','ev','ti'],right_on=['tag','event_id','track_id']); print(c,v,o,'| table events lost',len(L),'of which rescued by the pass-2 recipe',round(L.resc.mean(),2),'| gained',len(KEEP[c,v])-len(j))
b=pd.read_parquet('reco/I_base.parquet').rename(columns=dict(event_id='ev',acq_tag='tag')); b['tag']=b.tag.astype(str); t=KEEP['I','table']; L=t.merge(KEEP['I','base'][['tag','ev']].assign(k=1),on=['tag','ev'],how='left'); L=L[L.k.isna()]
print('tags: table',t.groupby('tag').size().to_dict(),'\n lost',L.groupby('tag').size().to_dict()); m=L.merge(b,on=['tag','ev'],how='left',suffixes=('','_b')); print('lost events present in my reco',m.x_ok.notna().mean().round(2),'x_ok',m.x_ok.mean(),'both-quality',(m.x_quality_ok_b.fillna(False).astype(bool)&m.y_quality_ok_b.fillna(False).astype(bool)).mean(),'y quality',m.y_quality_ok_b.astype(float).mean(),'x quality',m.x_quality_ok_b.astype(float).mean()); print(L[['x_n_seed','y_n_seed','x_n_strips','y_n_strips','ti']].describe().round(1).loc[['mean','50%']])
