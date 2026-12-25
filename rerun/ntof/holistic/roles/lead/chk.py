import pandas as pd,numpy as np,sys
from sept26_prelim_analysis import pass1_tracks as p
D='/media/ucla/work/ntof_pass1/context_r2/slim/'; O='/media/dylan/data/x17/sept26_prelim/slim/'; import os,glob
print('sub-runs in r2 slim',len(glob.glob(D+'*.parquet')),'old',len(glob.glob(O+'*.parquet')))
for run,sub in (('run_116','stat090_0003'),('run_156','stat090_0003')):
    f=f'ntof_hits_{run}_{sub}.parquet'; f=D+f if os.path.exists(D+f) else O+f
    h=pd.read_parquet(f,columns=['eventId','family','arm','detn','dt_ns','amp','tof','is_control']); h=h[~h.is_control.astype(bool)]
    print(run,h.family.unique(),h.det.unique() if 'det' in h else '')
    s=h[h.dt_ns.abs()<60]
    for a in 'ABCD':
        q=s[(s.arm==a)&(s.tof>12e6)]
        out=[]
        for fam in q.family.unique():
            z=q[q.family==fam]; z=z[z.amp>(100 if 'l' in fam.lower()[1:3] and fam.lower().startswith('p') else 20)]; hh,e=np.histogram(z.dt_ns,np.arange(-60,61,2)); out.append((fam,'peak %.0f'%(e[hh.argmax()]+1),'in25 %.3f'%(z.dt_ns.abs()<25).mean()))
        print('  ',a,out)
    # ends against track v
    t=p.read(['event_id','arm','subrun','y_local','tany','gated','dca_source_mm','t_since_flash_ns'],runs=[run]); t=t[(t.subrun==sub)&t.gated&(t.dca_source_mm<30)&(t.t_since_flash_ns>12e6)]
    w=h[(h.family.str.lower().str.startswith('w'))&(h.dt_ns.abs()<60)].copy(); w['g']=(w.detn-1)//2; w['odd']=w.detn%2
    for a in 'ACD':
        x=w[w.arm==a].groupby(['eventId','g','odd']).amp.max().unstack().dropna(); x['r']=np.log(x[1]/x[0]); m=t[t.arm==a].drop_duplicates('event_id',keep=False).merge(x.reset_index(),left_on='event_id',right_on='eventId'); print('   ends',a,len(m),'corr ln(odd/even) with y_local %.3f'%np.corrcoef(m.r,m.y_local)[0,1])
