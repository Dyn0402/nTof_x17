"""rawtof.py -- fetch tof and tflash (raw) of the wall and plastic trees for the bunches of 3 sub-runs of holistic/trigger/pulses from the official n_TOF files; late pulses only -> raw_<run>.parquet"""
import sys,json,time,xio,uproot,numpy as np,pandas as pd
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; F=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']; B=['BunchNumber','detn','tof','tflash','amp']
bun=lambda br,i:int(br.array(library='np',entry_start=int(br.entry_offsets[i]),entry_stop=int(br.entry_offsets[i])+1)[0])
def bis(br,b):
    lo,hi=0,br.num_baskets
    while lo<hi:
        k=(lo+hi)//2
        if bun(br,k)>=b: hi=k
        else: lo=k+1
    return lo
for s in sys.argv[1:]:
    r=s.split('_')[-1]; b=pd.read_parquet(H+s+'.bunches.parquet').bunch; b0,b1=int(b.min()),int(b.max()); t0=time.time(); x=xio.XF(f'root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run{r}.root'); f=uproot.open(x); P=[]
    for i,tr in enumerate([a+c for a in('WAL','PSS') for c in 'ABCD']):
        t=f[tr]; br=t['BunchNumber']; e0=int(br.entry_offsets[max(bis(br,b0)-1,0)]); e1=int(br.entry_offsets[min(bis(br,b1+1),br.num_baskets)])
        for e in range(e0,e1,5_000_000):
            z=min(e+5_000_000,e1); x.c=[]; x.prefetch(t,B,e,z); a=t.arrays(B,library='np',entry_start=e,entry_stop=z); fac=np.zeros(20)
            for c,v in F[tr].items(): fac[int(c)]=v
            mv=a['amp']*fac[a['detn'].astype(int)]; j=(a['tof']-a['tflash']>3.1e7)&np.isin(a['BunchNumber'],b)&(mv>=(0 if i<4 else 60)); P.append(pd.DataFrame(dict(bunch=a['BunchNumber'][j].astype('i4'),det=np.full(j.sum(),i,'i1'),detn=a['detn'][j].astype('i1'),tof=a['tof'][j].astype('f8'),tflash=a['tflash'][j].astype('f8'),mV=mv[j].astype('f4'))))
    pd.concat(P).to_parquet(f'raw_{r}.parquet',index=False); print(s,len(b),f'{x.got/1e6:.0f} MB {time.time()-t0:.0f}s',flush=True)
