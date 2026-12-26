"""s1.py -- seed level: late wall-confirmed pointing pass-2 D tracks (one per event) -> is there a live_cm seed over the track, per view?"""
import numpy as np,pandas as pd,sys,json
import live_cm
from ntof_tracking import wft_beam as wb
from wft import io as wio
from wft.calib import CalibrationBundle
import wft.seed as ws
B='/media/ucla/work/ntof_pass1/bundles/pf/D_E2_beam_L1'; cal=CalibrationBundle.load(B)
def cfgof(run,sub):
    base='/media/ucla/work/ntof_pass1/runs/' if (run,sub)==('run_145','stat090_0000') else '/media/ucla/work/claude-jobs/bcad1a92/wf/'
    return wb.BeamConfig(KEY='k',RUN=run,SUB_RUN=sub,DET_NAME='mx17_D',MX17_FEU_X=1,MX17_FEU_Y=2,BASE_PATH=base,OUT_BASE='/tmp')
if __name__=='__main__':
    tag='260805_14H06_000'; cfg=cfgof('run_145','stat090_0000'); pm=wio.strip_position_map(cfg)
    t=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/tracks/cache/trk_D.parquet',filters=[('tag','==',tag),('gated','==',True),('ms','>',30),('wall_D','==',True)]); print(len(t),t.columns.tolist())
    t=t.drop_duplicates('ev')
    wb.HEADON_RESCUE_BEAM=True
    H0=wb.read_hits_tag(wb.hits_file_for_tag(cfg,tag),(1,2)); S0=wb.seeds_from_hits_beam(H0,pm,1,2,hot=cal.hot,min_strips=3,dead=cal.dead)
    live_cm.install_beam(wb,cfg); H=wb.read_hits_tag(f'x_datrun_{tag}_feu-combined_hits.root',(1,2)); S=wb.seeds_from_hits_beam(H,pm,1,2,hot=cal.hot,min_strips=3,dead=cal.dead)
    print('hits per event',len(H0)/8300,len(H)/8300,'events seeded',len(S0),len(S))
    np.save('/tmp/dw_S.npy',np.array([S0,S],dtype=object),allow_pickle=True)
    C=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage2/run_145/stat090_0000/D/run_145_stat090_0000_{tag}_D.candidates.parquet'); print(C.columns.tolist()[:20])
    for n,s in (('hits',S0),('live',S)):
        r=[]
        for e in t.ev:
            q=[]
            for p,f in (('x',1),('y',2)):
                pos=s.get(e,{}).get(p,[]); q.append(len(pos)>0)
            r.append(q)
        r=np.array(r); print(n,'late wall-confirmed: seed in x',r[:,0].mean().round(3),'y',r[:,1].mean().round(3),'both',r.all(1).mean().round(3))
        if n=='live': print('no seed',t.ev[~r.all(1)].tolist()[:20])
