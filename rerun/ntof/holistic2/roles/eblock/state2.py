"""state.py DIR RUN SUB TAG -- state of every channel in every trigger (A, C, D; both views): sample-to-sample noise (rms of the second difference / sqrt 6),
baseline level and the blocked mask of live_cm.  -> state/<run>_<sub>_<tag>_<feu>.npz (triggers before 40 ms and every trigger's noise in units of 0.25 ADC)"""
import sys,glob,numpy as np,pandas as pd,time
from wft import io as wio
from rerun.ntof.ringing import live_cm as L
L.install()
d,run,sub,tag=sys.argv[1:5]; scan=run in('run_161','run_76')
if not scan: t=pd.read_parquet(f'/media/ucla/work/ntof_pass2/triggers/triggers_{run}_{sub}.parquet',columns=['tag','event_id','ntof_run','bunch','intensity_e10','has_beam','in_bunch','t_since_flash_ns','is_flash']); t=t[t.tag==tag].drop_duplicates('event_id').set_index('event_id')
for feu in (sys.argv[5:] or (3,4,7,8,1,2)):
    feu=int(feu); T0=time.time(); f=glob.glob(f'{d}/*_{tag}_{feu:02d}.root')[0]
    try: r=wio.FeuReader(f)
    except RuntimeError as e: print(run,sub,tag,feu,'FAILED',e); continue
    ev=[];W=[];B=[];M=[]
    for lo in range(0,r.n_entries,400):
        a=r.tree.arrays(['eventId','amplitude'],entry_start=lo,entry_stop=min(lo+400,r.n_entries),library='np')
        for e,x in zip(a['eventId'],a['amplitude']):
            if len(x)!=r.n_sample*512: continue
            X=x.reshape(-1,512); w=L.dnoise(X.astype(np.float32)); ev.append(int(e)); W.append(np.clip(np.round(w*4),0,255).astype(np.uint8)); M.append(np.clip(np.median(X-r.ped,0),-3e4,3e4).astype(np.int16)); B.append(np.packbits(r.ref.correct(X)[1]))
    ev=np.array(ev); q=None if scan else t.reindex(ev)
    if not scan: ms=q.t_since_flash_ns.to_numpy(float)/1e6; ok=q.in_bunch.fillna(False).to_numpy(bool)&q.has_beam.fillna(False).to_numpy(bool)
    if scan:
        a=r.tree.arrays(['eventId','timestamp'],library='np'); o=pd.Series(a['timestamp'].astype(float)*1e-5,index=a['eventId']).reindex(ev).to_numpy(); new=np.r_[True,np.diff(o)>500]; bi=np.cumsum(new)-1; st0=o[new]; ms=o-st0[bi]; ok=bi>0; fl=ms<=0; bun=bi; Iq=np.full(len(ev),np.nan)
    else: fl=q.is_flash.fillna(False).to_numpy(bool); bun=q.bunch.fillna(-1).to_numpy(int); Iq=q.intensity_e10.to_numpy(float)
    np.savez_compressed(f'state/{run}_{sub}_{tag}_{feu}.npz',ev=ev,ms=ms,ok=ok,flash=fl,bunch=bun,I=Iq,w=np.array(W),lev=np.array(M),blocked=np.array(B),ref=r.ref.ref,thr=r.ref.thr,never=r.ref.never,noise=r.noise,ped=r.ped,nfull=r.ref.nfull)
    m=ok&(ms>5)&(ms<6); print(run,sub,tag,feu,len(ev),'nfull',r.ref.nfull,'work 5-6 ms',round(1-np.unpackbits(np.array(B)[m],axis=1).mean(),3),round(time.time()-T0,1),'s',flush=True)
