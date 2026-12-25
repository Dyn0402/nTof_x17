"""master.py -- one row per beam trigger: scintillators of every arm (match/flags2, re-timed) + tracks of every arm (pass 2, tracks/cache) + stage-1 strip counts. -> mt/<run>_<sub>.parquet
fire = bit mask of the arms whose wall-group sum AND plastic bar are above the effective hard edges; trk = bit mask of arms with a gated track (|tan| < 0.5, B: gated_reco position only);
trkq = the same without low_charge / d_faint / d_hole / b_box flagged tracks; trkw = precut tracks (before the censored-window cut)."""
import glob,os,csv,sys,numpy as np,pandas as pd,pyarrow.parquet as pq,pyarrow.compute as pc,pyarrow as pa
pa.set_cpu_count(2); H='/media/ucla/work/ntof_pass2/holistic/'; WT=[26.,35.,38.,37.]; PT=[112.,136.,151.,130.]
reg=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False); reg=reg[reg['rclass']=='production']; TG=reg.groupby(['run','subrun']).tag.apply(set)
fs=sorted(glob.glob(H+'match/flags2/run_*.parquet')); runs=sorted({int(os.path.basename(f).split('_')[1]) for f in fs})
for r in runs:
    todo=[f for f in fs if f'/run_{r}_' in f and not os.path.exists('mt/'+os.path.basename(f))]
    if not todo: continue
    K={}
    for a in 'ABCD':
        c=['tag','ev','gated','gated_precut','low_charge','d_faint','d_hole','b_box','cosmic','x_local','y_local','tanx','tany','q_total']
        d=pq.read_table(H+f'tracks/cache/trk_{a}.parquet',columns=c,filters=[('run','=',r),('cosmic','=',False)]).to_pandas(); d['tag']=d.tag.astype(str); d['bad']=d.low_charge|d.d_faint|d.d_hole|d.b_box; K[a]=d
    S=pq.read_table(H+'tracks/cache/trg.parquet',columns=['eventId','tag','n_clean','n_hits','A_strips','B_strips','C_strips','D_strips'],filters=[('run','=',r)]).to_pandas(); S['tag']=S.tag.astype(str)
    for f in todo:
        n=os.path.basename(f)[:-8]; sub='_'.join(n.split('_')[2:]); tg=TG[(r,sub)]; d=pd.read_parquet(f); d=d[d.bunch>0].reset_index(drop=True); ix=pd.Index(d.eventId); o=pd.DataFrame(dict(eventId=d.eventId.astype('int32'),ntof=d.ntof_run,bunch=d.bunch,t=(d.t_ns/1e6).astype('f8'),marm=d.arm,matched=d.matched))
        fire=np.zeros(len(d),'i1')
        for i,a in enumerate('ABCD'):
            fire|=(((d[f'wmv_{a}']>=WT[i])&(d[f'pmv_{a}']>=PT[i])).to_numpy()<<i).astype('i1')
            for c in ('wmv','pmv','wg','pb','tw','tp'): o[f'{c}_{a}']=d[f'{c}_{a}']
        o['fire']=fire; 
        for k in('trk','trkq','trkw'): o[k]=np.zeros(len(d),'i1')
        for i,a in enumerate('ABCD'):
            q=K[a]; q=q[q.tag.isin(tg)]; q=q.sort_values('q_total',ascending=False)
            for k,m in (('trk',q.gated),('trkq',q.gated&~q.bad),('trkw',q.gated|q.gated_precut)):
                j=ix.get_indexer(q.ev[m].unique()); j=j[j>=0]; v=np.zeros(len(d),'i1'); v[j]=1<<i; o[k]|=v
            q=q[q.gated].drop_duplicates('ev').set_index('ev')[['x_local','y_local','q_total']].reindex(d.eventId).astype('f4'); o[f'x_{a}']=q.x_local.to_numpy(); o[f'y_{a}']=q.y_local.to_numpy(); o[f'q_{a}']=q.q_total.to_numpy()
        s=S[S.tag.isin(tg)].drop_duplicates('eventId').set_index('eventId').reindex(d.eventId)
        for a in 'ABCD': o[f'ns_{a}']=s[f'{a}_strips'].fillna(-1).clip(-1,30000).to_numpy().astype('i2')
        o.to_parquet('mt/'+n+'.parquet',index=False)
    print(r,len(todo),flush=True)
