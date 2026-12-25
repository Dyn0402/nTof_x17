"""bend_data.py ARM b12|cos NMAX -- the curved fit on real waveforms: run_145/stat090_0000 tag 000 (>= 20 ms, own trigger) or run_149 cosmics with a track in A and C."""
import os,sys
P='/media/ucla/work/ntof_pass2'; R='/home/dylan/PycharmProjects/nTof_x17'; HERE=os.path.dirname(os.path.abspath(__file__)); arm,what,NM=sys.argv[1],sys.argv[2],int(sys.argv[3])
base=P+'/overlay_runs/' if what=='b12' else '/home/dylan/scratch/ntof_insitu/beam/'
os.environ.update(X17_W_STRIP='35.1',WORK_DATA='/media/ucla/work',WFT_BEAM_BASE=base); sys.path[:0]=[R,R+'/rerun/ntof',HERE]; os.chdir(R)
import numpy as np,pandas as pd
import ntof_recipe as NR; NR.install(arm,'pass2')
from ntof_tracking import wft_beam as WB
from wft import io as wio,reco as wreco,model as wm,seed as wseed
import bendfit
GAP={'A':27.7,'C':29.1}[arm]; bpath=f'{P}/g4_sim/bundles/{arm}_sim'
os.environ['WFT_BEAM_MIN_STRIPS']='3'; wreco._worker_init(bpath); cal=wreco._CAL
T=pd.read_parquet(HERE+'/trk.parquet',filters=[('arm','in',['A','C']),('run','==','run_145' if what=='b12' else 'run_149'),('nt','==',1)])
if what=='b12': T=T[(T.arm==arm)&(T.coinc_this_arm==1)&(T.t_since_flash_ns>20e6)]
else: T['na']=T.groupby(['tag','event_id']).arm.transform('nunique'); T=T[(T.na==2)&(T.arm==arm)]
out=[]; subs=['stat090_0000'] if what=='b12' else sorted(x for x in os.listdir(base+'run_149') if x.startswith('cos'))
for sub in subs:
    cfg=WB.beam_config(arm,'run_145' if what=='b12' else 'run_149',sub); pm=wio.strip_position_map(cfg)
    for tag in WB.subrun_tags(cfg):
        t=T[(T.tag==tag)].set_index('event_id'); hf=WB.hits_file_for_tag(cfg,tag)
        if not len(t) or not hf: continue
        H=WB.read_hits_tag(hf,(cfg.MX17_FEU_X,cfg.MX17_FEU_Y)); H=H[H.eventId.isin(t.index)]
        seeds=WB.seeds_from_hits_beam(H,pm,cfg.MX17_FEU_X,cfg.MX17_FEU_Y,hot=cal.hot,min_strips=3,dead=cal.dead); pay=WB._windows_for_tag(cfg,tag,pm,seeds,set(seeds)&set(t.index),3,dead=cal.dead)
        for pl in pay:
            if pl[1] and len(out)<NM:
                for p in 'xy':
                    for w in (pl[1].get(p) or []): wm.set_nsamp(w['W'].shape[1]) if wm.NSAMP!=w['W'].shape[1] else None
                r=wreco._worker_fit(pl); e=pl[0]; d=dict(tag=tag,event_id=e,**{k:t.loc[e][k] for k in ('x_local','y_local','tanx','tany','x_q_sum','y_q_sum','t_since_flash_ns')})
                for p in 'xy':
                    if not r.get(p+'_ok'): continue
                    L=[x for x in (pl[1].get(p) or []) if min(x['pos'])-1<=r[p+'_p0']<=max(x['pos'])+1]
                    if not L: continue
                    try: b=bendfit.bend(max(L,key=lambda x:np.max(x['W'])),p,r[p+'_p0'],r[p+'_w'],r[p+'_t0'],GAP/cal.v_drift*1e3); b.pop('q'); d.update({f'{p}_b_{k}':v for k,v in b.items()}); d[p+'_fit_q']=r[p+'_q_sum']; d[p+'_tan']=r[p+'_tan_theta']
                    except Exception as ex: d[p+'_err']=repr(ex)[:80]
                out.append(d)
        print(sub,tag,len(out),flush=True)
        if len(out)>=NM: break
    if len(out)>=NM: break
pd.DataFrame(out).to_parquet(f'{HERE}/benddata_{arm}_{what}.parquet'); print('done',len(out))
