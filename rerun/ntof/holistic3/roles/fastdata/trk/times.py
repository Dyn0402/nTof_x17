"""times.py RUN SUB -- time since the flash of every trigger (first trigger of a group after a gap > 200 ms = flash; DREAM timestamp, 10 ns) -> times_<run>_<sub>.parquet, events_<run>_<sub>.txt (later than 1 ms)"""
import sys,glob,uproot,numpy as np,pandas as pd
r,s=sys.argv[1:3]; O=[]
for f in sorted(glob.glob(f'runs/run_{r}/{s}/decoded_root/*_03.root')):
    a=uproot.open(f)['nt'].arrays(['eventId','timestamp'],library='np'); ts=a['timestamp'].astype(float)*10e-6; st=np.r_[True,np.diff(ts)>200]; g=np.cumsum(st)-1; O.append(pd.DataFrame(dict(event_id=a['eventId'].astype('int64'),t_ms=ts-ts[st][g],pulse=g,tag=f[-10:-8])))
D=pd.concat(O); D.to_parquet(f'times_{r}_{s}.parquet',index=False); e=D[D.t_ms>1].event_id; np.savetxt(f'events_{r}_{s}.txt',e,fmt='%d'); print(r,s,'pulses',(D.t_ms==0).sum(),'late',len(e),'>5 ms',(D.t_ms>5).sum())
