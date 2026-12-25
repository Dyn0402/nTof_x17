import time,numpy as np; from xv import *
t0=time.time(); x,f=opn(224670); t=f['PSSA']; print(time.time()-t0, t.num_entries, len(t['tof'].entry_offsets), len(t['BunchNumber'].entry_offsets), t['tof'].entry_offsets[:3])
a=arr(x,t,['BunchNumber'],0,t.num_entries) ; print('bunch col',time.time()-t0,x.got/1e6); b=a['BunchNumber']; print((np.diff(b)<0).sum(), np.unique(b).size,b[0],b[-1])
t0=time.time(); g=x.got; q=arr(x,t,['tof','amp','detn','tflash','BunchNumber'],40_000_000,45_000_000); print(time.time()-t0,(x.got-g)/1e6, {k:v[:3] for k,v in q.items()})
