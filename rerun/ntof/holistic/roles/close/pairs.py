"""pairs.py -- pair tables with per-view shape features -> pair_{beam,cosmic}.parquet (one row per two-track event; 1 = stronger, 2 = weaker track)"""
import numpy as np,pandas as pd; O='/media/ucla/work/ntof_pass2/holistic/close/'
def prof(p):
    p=np.clip(np.asarray(p,float),0,None); s=p.sum(); 
    if s<=0: return dict(t05=np.nan,t95=np.nan,nb=0)
    c=np.r_[0,np.cumsum(p)/s]; f=lambda q:np.interp(q,c,np.arange(len(c)))*60; return dict(t05=f(.05),t95=f(.95),nb=(p>.15*p.max()).sum())
def table(ev,c):
    """ev: rows with run,subrun,tag,arm,event_id,track_id,tb,x_local...; c candidates"""
    K=['tag','arm','event_id']; s=c[c.track_id>=0].copy(); q=pd.DataFrame([prof(p) if p is not None else dict(t05=np.nan,t95=np.nan,nb=0) for p in s.q_profile],index=s.index); s=s.join(q); s['beg']=s.t0+s.t05; s['end']=s.t0+s.t95; s['chi']=s.chi2/s.dof
    F=['p0','t0','tan_theta','q_sum','n_strips','n_sig5','n_flagged_strips','split_child','split_replaced','rescued','slope_reliable','beg','end','nb','chi','rank','n_candidates']
    w=[s[s.plane==p].drop_duplicates(K+['track_id']).set_index(K+['track_id'])[F+(['ftst'] if p=='x' else [])].add_prefix(p+'_') for p in 'xy']; w=w[0].join(w[1],how='inner'); e=ev.merge(w.reset_index(),on=K+['track_id'],how='inner',suffixes=('','_c'))
    e=e.sort_values(K+['q_total'],ascending=[1,1,1,0]); n=e.groupby(K).track_id.transform('size'); e=e[n==2]; a,b=e.iloc[::2].reset_index(drop=True),e.iloc[1::2].reset_index(drop=True); assert (a.event_id==b.event_id).all() and (a.tag==b.tag).all()
    V=['track_id','x_local','y_local','tanx','tany','q_total','dca_source_mm','tb']+[f'{p}_{f}' for p in 'xy' for f in F]; r=a[[x for x in ('run','subrun','tag','arm','event_id','ms','x_ftst') if x in a]].copy()
    for v in V: r[v+'1']=a[v] if v in a else np.nan; r[v+'2']=b[v] if v in b else np.nan
    r['dx']=r.x_local2-r.x_local1; r['dy']=r.y_local2-r.y_local1; r['s']=np.maximum(abs(r.dx),abs(r.dy)); r['dt']=r.tb2-r.tb1; r['rq']=r.q_total2/r.q_total1; r['child']=r.x_split_child1|r.x_split_child2|r.y_split_child1|r.y_split_child2; r['resc']=r.x_rescued1|r.x_rescued2|r.y_rescued1|r.y_rescued2; return r
if __name__=='__main__':
    for nm in ('beam','cosmic'):
        r=table(pd.read_parquet(O+f'ev_{nm}.parquet'),pd.read_parquet(O+f'cand_{nm}.parquet')); r.to_parquet(O+f'pair_{nm}.parquet',index=False)
        for a in 'AC':
            q=r[r.arm==a]; print(nm,a,len(q),'close off',((abs(q.dt)>240)&(q.s<80)).sum(),'close in',((abs(q.dt)<120)&(q.s<80)).sum())
        if nm=='beam': z=r[(abs(r.dt)>240)&(r.s<80)]; print(z.run.value_counts().head(8).to_dict(), 'run_145',z[z.run=='run_145'].tag.value_counts().to_dict(),'in time run_145 tag', ((abs(r.dt)<120)&(r.s<80)&(r.tag=='260805_14H06_000')).sum())
