"""donors.py -- late tracks (> 30 ms, gated, own wall, < 40 mm from the capsule) of A, C, D and the channels in their column; local frame -> strip map check"""
import numpy as np,pandas as pd,glob
from wft import io as wio
from ntof_tracking import wft_beam as wb
FE={'A':(3,4),'C':(7,8),'D':(1,2)}
def posmap(arm):
    cfg=wb.BeamConfig(KEY='k',RUN='run_145',SUB_RUN='stat090_0000',DET_NAME=f'mx17_{arm}',MX17_FEU_X=FE[arm][0],MX17_FEU_Y=FE[arm][1],BASE_PATH='/media/ucla/work/ntof_pass1/runs/',OUT_BASE='/tmp'); pm=wio.strip_position_map(cfg); return {p:np.asarray(pm[f],float) for p,f in zip('xy',FE[arm])}
def late(run,sub,arm,lo=30e6,cut=40):
    c=['run','subrun','tag','event_id','arm','track_id','x_local','y_local','tanx','tany','x_p0','y_p0','x_tan_theta','y_tan_theta','x_q_sum','y_q_sum','gated','t_since_flash_ns','dca_source_mm','intensity_e10','q_rel','wall_'+arm]
    d=pd.read_parquet(f'/media/ucla/work/ntof_pass2/stage3_r4/tracks_{run}_{sub}.parquet',columns=c,filters=[('gated','==',True),('t_since_flash_ns','>',lo),('arm','==',arm)]); d=d[d['wall_'+arm].fillna(False).astype(bool)&(d.dca_source_mm<cut)]
    for q in ('run','subrun','tag','arm'): d[q]=d[q].astype(str)
    return d
if __name__=='__main__':
    c=['run','subrun','tag','event_id','arm','track_id','x_local','y_local','tanx','tany','x_p0','y_p0','x_tan_theta','y_tan_theta','gated','t_since_flash_ns','dca_source_mm','x_n_sig5','y_n_sig5','x_n_strips','y_n_strips','intensity_e10','q_rel']
    R=[]
    for f in sorted(glob.glob('/media/ucla/work/ntof_pass2/stage3_r4/tracks_run_*_stat090_*.parquet'))[::3]:
        d=pd.read_parquet(f,columns=c+['wall_A','wall_C','wall_D'],filters=[('gated','==',True),('t_since_flash_ns','>',30e6),('arm','in',['A','C','D'])])
        w=np.select([d.arm=='A',d.arm=='C'],[d.wall_A.fillna(False),d.wall_C.fillna(False)],d.wall_D.fillna(False)).astype(bool); R.append(d[w&(d.dca_source_mm<40)][c])
    d=pd.concat(R,ignore_index=True); 
    for q in ('run','subrun','tag','arm'): d[q]=d[q].astype(str)
    d.to_parquet('donors.parquet'); print(len(d),d.arm.value_counts().to_dict())
    for a,g in d.groupby('arm'):
        for p in 'xy':
            k=np.polyfit(g[p+'_local'],g[p+'_p0'],1); s=np.polyfit(g['tan'+p],g[p+'_tan_theta'],1); print(a,p,'p0 = %.3f %+.4f local'%(k[1],k[0]),'resid',np.std(g[p+'_p0']-np.polyval(k,g[p+'_local'])).round(4),'| tan slope %.3f'%s[0], 'strips above 5 sigma',g[p+'_n_sig5'].quantile([.1,.5,.9]).tolist(),'column',(g['tan'+p].abs()*28/0.78).quantile([.1,.5,.9]).round(1).tolist(), 'pos range',np.nanmin(posmap(a)[p]),np.nanmax(posmap(a)[p]),np.isfinite(posmap(a)[p]).sum())
