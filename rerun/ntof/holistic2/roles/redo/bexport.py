"""bexport.py -- does the complete slim export change the wall and plastic efficiency of arm B (scint_stack has no B)?  Tracks of B on r4 (gated, late > 10 ms, own trigger NOT asked), runs 110 and 114, only triggers that the old export contains; efficiency of each wall group (both ends) and bar in 25 mm bins of the
predicted position, old export against complete export. -> bexport.csv"""
import glob,numpy as np,pandas as pd; O={'old':'/media/dylan/data/x17/sept26_prelim/slim/','new':'/media/ucla/work/ntof_pass1/context_r2/slim/'}; V='/media/ucla/work/ntof_pass2/stage3_r4/'; R=[]; N=[]
for f in sorted(glob.glob(V+'tracks_run_110_stat*.parquet')+glob.glob(V+'tracks_run_114_stat*.parquet')):
    k=f.split('tracks_')[1][:-8]; t=pd.read_parquet(f,columns=['arm','event_id','gated','b_tanx','x_local','t_since_flash_ns','ntof_run'],filters=[('arm','=','B')]); t=t[t.gated.astype(bool)&(t.t_since_flash_ns>10e6)&t.b_tanx.notna()].drop_duplicates('event_id'); t['u']=t.x_local.astype(float)+t.b_tanx*97.4; t['up']=t.x_local.astype(float)+t.b_tanx*190.
    ev=pd.read_parquet(O['old']+f'ntof_hits_{k}.parquet',columns=['eventId']).eventId.unique(); N0=len(t); t=t[t.event_id.isin(ev)].copy(); print(k,'tracks',N0,'in triggers of the old export',len(t))
    for e,d in O.items():
        h=pd.read_parquet(d+f'ntof_hits_{k}.parquet',columns=['eventId','family','detn','det','dt_ns','is_control','arm'],filters=[('arm','=','B')]); h=h[h.dt_ns.between(-100,60)&(h.is_control==0)]
        w=h[h.family=='WAL']; g=(w.detn-1)//2; both=w.assign(g=g).groupby(['eventId','g']).detn.nunique(); both=both[both>=2].reset_index(); p=h[h.family=='PSS'] if (h.family=='PSS').any() else h[h.family.astype(str).str.startswith('P')]
        for q in range(4): t[f'{e}_w{q}']=t.event_id.isin(both[both.g==q].eventId)
        for q in sorted(p.detn.unique()): t[f'{e}_p{q}']=t.event_id.isin(p[p.detn==q].eventId)
    R.append(t.assign(sub=k))
T=pd.concat(R); print(T.groupby('sub').ntof_run.nunique().to_string()); print(len(T),'tracks'); c=[x[4:] for x in T if x.startswith('new_')]; T['b']=np.floor(T.u/25); T['bp']=np.floor(T.up/25)
for x in c:
    if 'old_'+x not in T: continue
    g=T.groupby('b' if x[0]=='w' else 'bp').agg(n=('u','size'),old=('old_'+x,'mean'),new=('new_'+x,'mean')); g=g[g.n>400]; g['x']=x; N.append(g.reset_index(names='bin')); print(x,'overall old %.4f new %.4f'%(T['old_'+x].mean(),T['new_'+x].mean()),'largest |change| in a bin %.4f'%(g.new-g.old).abs().max(), 'mean in the plateau old %.4f new %.4f'%tuple(g[g.new>.6*g.new.max()][['old','new']].mean()))
pd.concat(N).to_csv('bexport.csv',index=False)
