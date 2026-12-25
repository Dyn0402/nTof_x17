"""lostcand.py -- T-c: what the reconstruction has in late own-arm triggers without a good track (data, stage-2 candidates and stage-3 flags, 60 sub-runs of runs >= 84), and the same for digitised lone 12B."""
from dgc import *; import glob; rng=np.random.default_rng(3); S2=P+'/stage2/'; S3=P+'/stage3_vt/'
fs=[f for f in sorted(glob.glob(P+'/holistic/match/flags3/run_*.parquet')) if int(os.path.basename(f).split('_')[1])>=84 and os.path.exists(S3+'tracks_'+os.path.basename(f))]; fs=[fs[i] for i in sorted(rng.choice(len(fs),60,replace=False))]
def cat(c,s3good,s3pair):   # c: candidates of one event
    if s3good: return 'good'
    if s3pair: return 'reco-gated, later cut'
    v=set(c.plane) if len(c) else set()
    if not v: return 'no candidate'
    if len(v)==1: return 'one view only: '+v.pop()
    t=c[c.track_id>=0]; g=t.groupby('track_id'); 
    if len(t) and (g.plane.nunique()==2).any():
        b=t[t.track_id.isin(g.plane.nunique().pipe(lambda z:z[z==2]).index)].groupby('track_id').first().shape and t; z=[d for _,d in b.groupby('track_id') if len(d)==2]
        w=max(z,key=lambda d:d.q_sum.sum()); r=[]
        if (~w.plausible.astype(bool)).any(): r.append('implausible')
        if (abs(w.tan_theta)>=.5).any(): r.append('|tan|>0.5')
        return 'pair, not gated: '+('+'.join(r) or 'x-y not coincident')
    return 'both views, not paired'
D={};EV=[]
for f in fs:
    b=os.path.basename(f)[:-8]; run='_'.join(b.split('_')[:2]); sub='_'.join(b.split('_')[2:]); s=pd.read_parquet(f,columns=['eventId','bunch','ntof_run','t_ns','arm','wmv_A','pmv_A','wmv_C','pmv_C','wg_A','wg_C','pb_A','pb_C']); s=s[s.t_ns.between(25e6,76e6)]; t=pd.read_parquet(S3+f'tracks_{b}.parquet',columns=['arm','event_id','gated','gated_reco'])
    for K,k in (('A',0),('C',2)):
        q=s[s.arm==k]; a=t[t.arm==K]; gd=set(a[a.gated.fillna(False).astype(bool)].event_id); gr=set(a[a.gated_reco.fillna(False).astype(bool)].event_id); cs=[pd.read_parquet(z,columns=['event_id','plane','track_id','track_gated','p0','tan_theta','q_sum','plausible','quality_ok','chi2','dof','t0'],filters=[('event_id','in',q.eventId.tolist())]) for z in glob.glob(S2+f'{run}/{sub}/{K}/*.candidates.parquet')]
        if not cs: continue
        c=pd.concat(cs); G=dict(list(c.groupby('event_id'))); e0=c.iloc[:0]
        for e in q.itertuples(): x=cat(G.get(e.eventId,e0),e.eventId in gd,e.eventId in gr); D[K,x]=D.get((K,x),0)+1; EV.append((K,b,e.ntof_run,e.bunch,e.t_ns,x=='good',x,getattr(e,'wmv_'+K),getattr(e,'pmv_'+K),getattr(e,'wg_'+K),getattr(e,'pb_'+K),e.eventId))
EV=pd.DataFrame(EV,columns=['arm','sub','ntof_run','bunch','t','good','cat','w','p','wg','pb','ev']); EV.to_parquet(O+'lost_events.parquet')
T=EV.groupby(['arm','cat']).size().unstack(0,fill_value=0); T=T/T.sum(); 
for a in 'AC':
    r=pd.concat([pd.read_parquet(z) for z in glob.glob(O+f'out/{a}_*.parquet')]); r=r[r.kind=='lone_p']; o=[]
    for js in r.cand:
        c=pd.DataFrame(json.loads(js) if isinstance(js,str) else [],columns=list(KS)+['ftst']); c['plausible']=True; c['track_id']=c.track_id.fillna(-1); g=good(js); x=cat(c,len(g)>0,any(u['track_gated'] and v['track_gated'] and abs(u['tan_theta'])<.5 and abs(v['tan_theta'])<.5 for u,v in tr(js))); o.append('pair, not gated: '+('|tan|>0.5' if '|tan|' in x else 'implausible') if x.startswith('pair') else x)
    T[a+' digi']=pd.Series(o).value_counts(normalize=True); print(a,'data',(EV.arm==a).sum(),'digitised',len(r))
print(T.fillna(0).round(4).to_string()); T.to_csv(O+'lost_categories.csv')
# T-b: correlation of successive late own-arm triggers in one bunch, and scatter between sub-runs
for a in 'AC':
    d=EV[EV.arm==a].sort_values(['sub','ntof_run','bunch','t']); g=d.good.to_numpy(float); same=(d['sub'].to_numpy()[1:]==d['sub'].to_numpy()[:-1])&(d.bunch.to_numpy()[1:]==d.bunch.to_numpy()[:-1])&(d.ntof_run.to_numpy()[1:]==d.ntof_run.to_numpy()[:-1]); c=np.corrcoef(g[1:][same],g[:-1][same])[0,1]; k=d.groupby('sub').good.agg(['mean','size']); m=d.good.mean(); chi=((k['mean']-m)**2*k['size']/(m*(1-m))).sum(); print(a,'track fraction %.3f; correlation of neighbours in a bunch %.4f +- %.4f (%d pairs); sub-run chi2 %.0f/%d'%(m,c,same.sum()**-.5,same.sum(),chi,len(k)-1))
