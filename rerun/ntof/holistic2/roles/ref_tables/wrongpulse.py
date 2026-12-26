"""wrongpulse.py -- B tracks that got the velocity of another pulse: bdrift keys its pulse state on (run, subrun, bunch) without the n_TOF run"""
import pandas as pd,numpy as np; from cm import *
q=pd.read_parquet(H2+'/bdrift/out/b_bunches.parquet',columns=['run','subrun','ntof_run','bunch','quality','v_state','t_local_unix']); L=239.1
W=[]
for k,nt in(('run_116_stat090_0000',224632),('run_79_stat090_0008',224576)):
    b=pd.read_parquet(f'cache/b/{k}.parquet'); b=b[b.b_v_state.notna()&(b.t_since_flash_ns>15e6)&b.x_local.abs().lt(150)]; run,sub=int(k.split('_')[1]),k.split('_',2)[2]; s=q[(q.run==run)&(q.subrun==sub)]; j=b.merge(s[['ntof_run','bunch','v_state']].rename(columns=dict(ntof_run='nt_state')),on='bunch',how='left')
    print(k,'share of B tracks (> 15 ms) with a state from another n_TOF run',(j.nt_state.astype(float)!=j.ntof_run.astype(float)).mean(), 'v agrees with that pulse',np.nanmedian(abs(j.v_state-j.b_v_state)))
    lo,hi=b[b.ntof_run==nt].bunch.min(),b[b.ntof_run==nt].bunch.max(); prev=b.ntof_run.max()-1
    for lab,m in(('wrong pulse (n_TOF %d)'%nt,b.ntof_run==nt),('same bunch numbers, right run (contaminated by the others)',(b.ntof_run==prev)&b.bunch.between(lo,hi)),('other pulses',(b.ntof_run!=nt)&~((b.ntof_run==prev)&b.bunch.between(lo,hi)))):
        d=b[m&b.b_quality.isin(['I','II','III'])&b.b_clean]; r=d.b_tanx-(d.x_local-14)/L; 
        # velocity that the tracks themselves want (pointing), median of w / expected
        e=b[m&b.x_quality_ok.astype(bool)&b.wall_B.astype('boolean').fillna(False).astype(bool)]; u=(e.x_local-13)/L; z=u.abs()>.12; print('  ',lab,'gated n',len(d),'median |tan x - capsule|',round(r.abs().median(),3),'within 0.15',round((r.abs()<.15).mean(),3),'| true/assigned velocity: median',round(np.median((e.x_w*1000/u/e.b_v_state)[z]),2),'corr per pulse',end=' '); g=e[z].assign(w=(e.x_w*1000/u)[z]).groupby(['ntof_run','bunch']).agg(w=('w','median'),v=('b_v_state','first'),n=('w','size')); g=g[g.n>=3]; print(round(g.w.clip(0,45).corr(g.v),2),len(g))
g=q.groupby(['run','subrun']).ntof_run.nunique(); print('sub-runs with more than one n_TOF run in the state table',(g>1).sum()); 
# all pulses with triggers, not in the table, by sub-run
M=[]
for f in sorted(glob.glob(TR+'*.parquet')):
    t=pd.read_parquet(f,columns=['ntof_run','bunch','in_bunch','has_beam']).query('in_bunch and has_beam').drop_duplicates(['ntof_run','bunch']); k=os.path.basename(f)[9:-8]; s=q[(q.run==int(k.split('_')[1]))&(q.subrun==k.split('_',2)[2])]; i=t.astype({'ntof_run':'int64','bunch':'int64'}).merge(s[['ntof_run','bunch','quality']].astype({'ntof_run':'int64','bunch':'int64'}),on=['ntof_run','bunch'],how='left'); b=i.groupby('bunch').ntof_run.nunique(); M.append((k,len(i),int(i.quality.isna().sum()),int((b>1).sum())))
M=pd.DataFrame(M,columns='key pulses no_state repeated_bunch_number'.split()); print(M[(M.no_state>3)|(M.repeated_bunch_number>0)].to_string()); M.to_csv('b_state_missing.csv',index=False)
