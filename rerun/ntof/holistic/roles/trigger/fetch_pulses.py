"""fetch_pulses.py PART NPART [NB] -- wall (all) and plastic (>= 20 mV) pulses later than 0.9 ms after the flash, NB consecutive beam bunches of one
sub-run per DREAM run, from the full n_TOF trees on EOS (official v4 = prod_v12 recipe). -> pulses/<run>_<sub>_<ntof>.parquet + .bunches.parquet"""
import sys,os,json,time,glob,xio,uproot,numpy as np,pandas as pd
part,npart=int(sys.argv[1]),int(sys.argv[2]); NB=int(sys.argv[3]) if len(sys.argv)>3 else 160
H='/media/ucla/work/ntof_pass2/holistic/'; m=pd.read_csv(H+'scint/submap.csv',dtype=str).dropna(); m=m[~m.ntof_runs.str.contains(';')]
m['n']=m.run.str[4:].astype(int); S=[]
for r,g in m.groupby('n'):
    S.append(g.iloc[len(g)//2]);
    if len(g)>=8: S.append(g.iloc[1])
    if len(g)>=14: S.append(g.iloc[-2])
OFF='root://eospublic.cern.ch//eos/experiment/ntof/processing/official/done/run%s.root'
F=json.load(open('/home/dylan/PycharmProjects/nTof_x17/mx_july_beam_qa/calib/adc_to_mv_run224524.json'))['factors']
B=['BunchNumber','detn','tof','tflash','amp']
def bun(x,br,i):                                   # bunch at the first entry of basket i
    return int(br.basket(i).data[0]) if False else int(br.array(library='np',entry_start=int(br.entry_offsets[i]),entry_stop=int(br.entry_offsets[i])+1)[0])
def bis(x,br,b):                                   # first basket index whose first entry has bunch >= b
    lo,hi=0,br.num_baskets
    while lo<hi:
        k=(lo+hi)//2
        if bun(x,br,k)>=b: hi=k
        else: lo=k+1
    return lo
for q,s in enumerate(S):
    if q%npart!=part: continue
    o=f'pulses/{s.run}_{s.subrun}_{s.ntof_runs}'
    if os.path.exists(o+'.bunches.parquet'): continue
    ev=H+f'match/slimev/{s.run}_{s.subrun}_{s.ntof_runs}_bunches.parquet'
    if not os.path.exists(ev): print('no slimev',s.run,s.subrun); continue
    b=pd.read_parquet(ev); b=b[(b.has_beam>0)&(b.n_triggers>5)&(b.fitted>0)].sort_values('bunch'); k=max(0,len(b)//2-NB//2); b=b.iloc[k:k+NB]; b0,b1=int(b.bunch.min()),int(b.bunch.max()); t0=time.time(); P=[]; got=0
    try:
        x=xio.XF(OFF%s.ntof_runs); f=uproot.open(x)
        for i,tr in enumerate([a+c for a in('WAL','PSS') for c in 'ABCD']):
            t=f[tr]; br=t['BunchNumber']; e0=int(br.entry_offsets[max(bis(x,br,b0)-1,0)]); e1=int(br.entry_offsets[min(bis(x,br,b1+1),br.num_baskets)])
            for e in range(e0,e1,6_000_000):
                z=min(e+6_000_000,e1); x.c=[]; x.prefetch(t,B,e,z); a=t.arrays(B,library='np',entry_start=e,entry_stop=z); fac=np.zeros(20); 
                for c,v in F[tr].items(): fac[int(c)]=v
                mv=a['amp']*fac[a['detn'].astype(int)]; ts=a['tof']-a['tflash']; j=(ts>9e5)&(a['BunchNumber']>=b0)&(a['BunchNumber']<=b1)&(mv>=(0 if i<4 else 20))
                P.append(pd.DataFrame(dict(bunch=a['BunchNumber'][j].astype('i4'),det=np.full(j.sum(),i,'i1'),detn=a['detn'][j].astype('i1'),t_ns=ts[j].astype('f8'),mV=mv[j].astype('f4'))))
        d=pd.concat(P,ignore_index=True); d.to_parquet(o+'.parquet',index=False); b.to_parquet(o+'.bunches.parquet',index=False); print(s.run,s.subrun,s.ntof_runs,b0,b1,len(b),len(d),f'{time.time()-t0:.0f}s {x.got/1e6:.0f}MB',flush=True)
    except Exception as ex: print(s.run,s.subrun,'ERR',repr(ex)[:300],flush=True)
