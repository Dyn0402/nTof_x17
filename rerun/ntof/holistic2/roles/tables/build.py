"""build.py PART NPART [--only STEM] -- stage3_r4: every column of the present analysis view (stage3_vt) + the columns below.  The plain names keep their meaning, except
  wall_/plastic_/coinc_<arm>, n_coinc_arms, coinc_this_arm : rebuilt (ntof_center.py; the old ones stay as coinc_<arm>_old, coinc_this_arm_old)
  gated : A, C, D: old gated AND hv_ok.  B, beam runs: quality I-III and clean of role bdrift.  B, beam-off: unchanged.  The old one stays as gated_r3
  t_since_flash_ns, e_neutron_keV, bunch, is_flash, ntof_run : filled where they were null and the DREAM burst has an n_TOF bunch (run_104/stat090_0016; ntof_run was empty in 3/4 of the sub-runs).
Needs triggers/, cache/feat/, cal/*.  -> stage3_r4/tracks_<run>_<sub>.parquet + .meta.json"""
import sys,os,glob,json,time,shutil,numpy as np,pandas as pd,pyarrow as pa,pyarrow.parquet as pq
import trackcols as TC
SRC='/media/ucla/work/ntof_pass2/stage3_vt/'; OUT=os.environ.get('X17_R4_OUT','/media/dylan/data/x17/holistic2/tables/stage3_r4')+'/'; ARMS='ABCD'
def split_events(d,X,T,hit):
    """A trigger is one (run, subrun, event_id); its acquisition tag must be that of the track.  One exception is real (run_139/stat090_0002 event 16717, run_158/stat090_0001 event 16682): DREAM closed the
    acquisition file inside the event, so its hits and tracks are in the next file while the trigger list has the first.  Allowed only for the LAST event of one tag seen from the NEXT tag, with the same time (the tracks carry the n_TOF clock, the trigger list the DREAM clock: they differ by 1e-4 of the time everywhere)."""
    a,b=X.tag.to_numpy(),d.tag.to_numpy(); m=hit&(a!=b)
    if not m.any(): return 0
    g=T.reset_index().groupby('tag').event_id.agg(['min','max']).sort_values('min'); nxt=dict(zip(g.index[:-1],g.index[1:])); last=g['max'].to_dict(); dt=(d.t_since_flash_ns.to_numpy(float)-X.t_since_flash_ns.to_numpy(float))
    for i in m.nonzero()[0]: assert nxt.get(a[i])==b[i] and last[a[i]]==d.event_id.to_numpy()[i] and not abs(dt[i])>1e3+2e-4*abs(d.t_since_flash_ns.to_numpy(float)[i]),(d.event_id.to_numpy()[i],a[i],b[i],dt[i])
    return int(m.sum())
def one(stem):
    f=SRC+stem+'.parquet'; d=pd.read_parquet(f); n=len(d); key=stem[len('tracks_'):]; run=int(key.split('_')[1]); new={}; info={}
    d['tag']=d.tag.astype(str); d['arm']=d.arm.astype(str); order=d.index
    trf=f'triggers/triggers_{key}.parquet'
    if os.path.exists(trf):
        T=pd.read_parquet(trf); K=['event_id','tag']; T['tag']=T.tag.astype(str); T=T.set_index('event_id'); ev=d.event_id.to_numpy(); 
        assert T.index.is_unique; X=T.reindex(ev); hit=X.tag.notna().to_numpy(); info['split_event_rows']=split_events(d,X,T,hit); info['rows_without_trigger']=int((~hit).sum()); X.index=order
        d['t_wall']=X.t_wall; d['t_burst_ns']=X.t_burst_ns; hf=X.has_flags.astype('boolean').fillna(False).astype(bool)|X.is_flash.astype('boolean').fillna(False).astype(bool)
        for a in ARMS: d[f'coinc_{a}_old']=d[f'coinc_{a}'].astype('boolean')
        d['coinc_this_arm_old']=d.coinc_this_arm.astype('Int64')
        for fam in('wall','plastic','coinc','liq','trig'):
            for a in ARMS: d[f'{fam}_{a}']=X[f'{fam}_{a}'].astype(bool) if hf.all() else X[f'{fam}_{a}'].astype('boolean').where(hf)
        for c in('n_coinc_arms','n_wall_arms','trig_arm'): d[c]=X[c].astype('int64') if hf.all() else X[c].astype('Int64').where(hf)
        for fam,c in(('coinc','coinc_this_arm'),('trig','trig_this_arm')):
            v=np.zeros(n,bool)
            for a in ARMS: v|=((d.arm==a)&d[f'{fam}_{a}'].fillna(False).astype(bool)).to_numpy()
            d[c]=v.astype('int64') if fam=='coinc' else v
        for fam in('wall_mv','plastic_mv'):
            v=np.full(n,np.nan,'f4')
            for a in ARMS: m=(d.arm==a).to_numpy(); v[m]=X[f'{fam}_{a}'].to_numpy()[m]
            d[fam+'_this_arm']=v
        d['intensity_e10']=X.intensity_e10; d['ntof_run']=X.ntof_run.astype('Int32'); ib=X.in_bunch.astype('boolean').fillna(False).astype(bool)
        z=d.t_since_flash_ns.isna()&ib; info['time_filled']=int(z.sum())
        if z.any():
            d['t_since_flash_ns']=d.t_since_flash_ns.where(~z,X.t_since_flash_ns)
            for c,t in(('bunch','Int32'),): d[c]=d[c].astype('Int64').where(~z,X[c].astype('Int64')).astype(t)
            d['is_flash']=d.is_flash.astype('Float64').where(~z,X.is_flash.astype('Float64')).astype('UInt8')
            from sept26_prelim_analysis.neutron_energy import energy_keV
            d['e_neutron_keV']=d.e_neutron_keV.where(~z|(d.t_since_flash_ns<=0),pd.Series(energy_keV(d.t_since_flash_ns.clip(lower=1.).to_numpy()),index=order))
    else:
        for c in('t_wall','t_burst_ns','intensity_e10','wall_mv_this_arm','plastic_mv_this_arm'): d[c]=np.nan
        for c in[f'{x}_{a}' for x in('liq','trig') for a in ARMS]: d[c]=pd.Series(pd.NA,index=order,dtype='boolean')
        for a in ARMS: d[f'coinc_{a}_old']=pd.Series(pd.NA,index=order,dtype='boolean')
        for c in('coinc_this_arm_old','n_wall_arms','trig_arm'): d[c]=pd.Series(pd.NA,index=order,dtype='Int64')
        d['trig_this_arm']=False
    ff=f'cache/feat/{key}.parquet'; F=pd.read_parquet(ff) if os.path.exists(ff) else None
    d=TC.add(d,run,os.path.exists(trf),F,info); assert len(d)==n and (d.index==order).all()
    d['gated_r3']=d.gated.astype('boolean').fillna(False).astype(bool); d['gated']=d.gated_r3&d.hv_ok
    d=TC.add_b(d,run,key.split('_',2)[2],os.path.exists(trf),info)
    info.update(n_tracks=n,n_gated_r3=int(d.gated_r3.sum()),n_gated=int(d.gated.sum()),n_point_like=int((d.point_like&d.gated).sum()))
    os.makedirs(OUT,exist_ok=True); d.to_parquet(OUT+stem+'.parquet.tmp',index=False,compression='zstd'); os.replace(OUT+stem+'.parquet.tmp',OUT+stem+'.parquet')
    m=json.load(open(SRC+stem+'.meta.json')); m['r4']=dict(info,built=time.strftime('%Y-%m-%dT%H:%M:%S'),source=os.path.realpath(SRC),calibration=TC.md5()); m['n_gated_vt_r3']=m.get('n_gated_vt'); json.dump(m,open(OUT+stem+'.meta.json','w')); return info
if __name__=='__main__':
    if '--only' in sys.argv: L=[sys.argv[sys.argv.index('--only')+1]]
    else: p,q=int(sys.argv[1]),int(sys.argv[2]); L=sorted((os.path.basename(f)[:-8] for f in glob.glob(SRC+'tracks_run_*.parquet')),key=lambda s:('cos' in s,s))[p::q]
    for s in L:
        if os.path.exists(OUT+s+'.meta.json') and '--only' not in sys.argv: continue
        t=time.time(); print(s,one(s),round(time.time()-t,1),flush=True)
