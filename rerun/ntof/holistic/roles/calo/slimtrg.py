"""slimtrg.py -- every DREAM trigger >= 2 ms (no track asked) of every third sub-run: per arm wall groups (both ends), bars, liquid, saturation, plus the wall in the off window.  From the n_TOF slims.  -> slimtrg/<run_subrun>.parquet.  As team/trigger/data_all_trig_t5.py plus liquid, flags, earlier times."""
import pandas as pd,numpy as np,glob,os,time
fs=[f for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/ana/slim/ntof_hits_run_*_????.parquet'))][1::3]; os.makedirs('slimtrg',exist_ok=True); t0=time.time()
def piv(x,lo,hi,s):
    x=x[(x.dt_ns>=lo)&(x.dt_ns<=hi)]; m=x.groupby(['eventId','arm','c']).mv.max().unstack(fill_value=0).reindex(columns=[f'w{i}' for i in range(1,9)]+['p1','p2','l'],fill_value=0)
    o=pd.DataFrame(index=m.index)
    for g in range(4): u,v=m[f'w{2*g+1}'],m[f'w{2*g+2}']; o[f'g{g}{s}']=np.where((u>0)&(v>0),u+v,0).astype('f4')
    for c in('p1','p2','l'): o[c+s]=m[c].astype('f4')
    return o
for f in fs:
    o='slimtrg/'+f.split('ntof_hits_')[1]
    if os.path.exists(o): continue
    h=pd.read_parquet(f,columns=['eventId','det','detn','tof','dt_ns','amp','satuflag','is_control']); h=h[(h.is_control==0)&(h.det<12)]
    t=(h.tof-h.dt_ns).groupby(h.eventId).median(); h=h[h.eventId.isin(t.index[(t>=2e6)&(t<80e6)])].copy(); h['arm']=(h.det%4).astype('i1'); h['mv']=h.amp*.0306; h['c']=np.where(h.det<4,'w'+h.detn.astype(str),np.where(h.det<8,'p'+h.detn.astype(str),'l'))
    r=piv(h,-100,60,'').join(piv(h,-560,-400,'o'),how='left').fillna(0); s=h[(h.det>=4)&(h.det<8)&(h.satuflag>0)&(h.dt_ns.between(-100,60))].groupby(['eventId','arm']).size().rename('sat'); r=r.join(s).fillna({'sat':0}).reset_index(); r['t']=(r.eventId.map(t)/1e6).astype('f4'); r=r[(r[['p1','p2']].max(axis=1)>0)|(r[['g0','g1','g2','g3']].max(axis=1)>0)]
    r.to_parquet(o,index=False); print(o,len(r),f'{time.time()-t0:.0f}s',flush=True)
