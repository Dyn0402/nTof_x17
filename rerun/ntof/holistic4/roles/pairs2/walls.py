"""walls.py part npart -- all wall and plastic hits within +-1000 ns of the trigger, on one time reference per bunch (ntof_center.centre), for the events of cache/sel. -> cache/hits/<run>_<sub>.parquet: event_id, det (0-3 wall A-D, 4-7 plastic), dn, mv, y
y = 0 for the arm that made the trigger (own latency of each arm removed); times between arms need the arm constants of zeros.py. Also the arm latencies."""
import sys,os,glob,json,numpy as np,pandas as pd; from pathlib import Path
from sept26_prelim_analysis import ntof_center as nc
M='/media/ucla/work/ntof_pass2/holistic/match/slimev/'; FM=nc.mv_factors(); S=['/media/ucla/work/ntof_pass1/context_r2/slim/','/media/dylan/data/x17/sept26_prelim/slim/']; os.makedirs('cache/hits',exist_ok=True)
def one(n):
    s=pd.read_parquet(f'cache/sel/{n}.parquet',columns=['event_id','cosmic']); 
    if len(s)==0 or s.cosmic.any(): return
    e=pd.concat([pd.read_parquet(f).assign(ntof_run=int(f.split('_')[-2])) for f in glob.glob(f'{M}{n}_2*_events.parquet')],ignore_index=True); e=e[e.is_flash==0].sort_values('eventId').reset_index(drop=True); e['bunch_key']=e.ntof_run.astype('int64')*100000+e.bunch
    f=next(x+f'ntof_hits_{n}.parquet' for x in S if os.path.exists(x+f'ntof_hits_{n}.parquet'))
    h=pd.read_parquet(f,columns=['eventId','det','detn','dt_ns','amp','is_control','tof'],filters=[('det','<',8)])
    c,i=nc.centre(e,h,FM); k=~c['control']&np.isin(e.eventId.to_numpy()[c['ix']],s.event_id.unique())&(c['mv']>4)
    d=pd.DataFrame(dict(event_id=e.eventId.to_numpy()[c['ix']][k],det=c['det'][k].astype('int8'),dn=c['dn'][k].astype('int8'),mv=c['mv'][k].astype('f4'),y=c['y'][k].astype('f4'))); d.to_parquet(f'cache/hits/{n}.parquet',index=False); return len(d),i['arm_latency'].round(1).tolist()
if __name__=='__main__':
    p,q=int(sys.argv[1]),int(sys.argv[2]); L=sorted(Path(x).stem[7:] for x in glob.glob('/media/ucla/work/ntof_pass2/stage3_r5/tracks_run_*.parquet')); L=[n for n in L if int(n.split('_')[1])>=84][p::q]
    import time
    for n in L:
        while not os.path.exists(f'cache/sel/{n}.parquet'): time.sleep(2)
        if not os.path.exists(f'cache/hits/{n}.parquet'):
            t=time.time(); r=one(n)
            if r: print(n,*r,round(time.time()-t,1),flush=True)
