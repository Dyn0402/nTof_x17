"""pullw.py RUN NB -> red/wall_RUN.parquet: all wall pulses (both ends) and plastic pulses >= 4 mV, 2-20 ms after the flash, first NB bunches (official v12 trees, .0306 mV/ADC)."""
import sys,os,time,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/scint'); from xv import *
def _pf(s,branches,a,b):
    s.c={}; ch=[]
    for br in branches:
        e=br.entry_offsets
        for i in range(len(e)-1):
            if e[i+1]>a and e[i]<b:
                o=int(br.member('fBasketSeek')[i]); n=int(br.member('fBasketBytes')[i]); d=[]
                for z in range(0,n,1_900_000):
                    st,r=s.f.read(o+z,min(1_900_000,n-z)); assert st.ok,st.message; d.append(r)
                s.c[o]=b''.join(d); s.got+=n
    s.k=sorted(s.c)
XV.prefetch=_pf

r,NB=int(sys.argv[1]),int(sys.argv[2]); x,f=opn(r); t0=time.time(); D=[]; i=f['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); b=np.sort(i['BunchNumber']); hi=b[min(NB,len(b)-1)]; I=pd.DataFrame(dict(bunch=i['BunchNumber'],ppp=i['PulseIntensity'])); I=I[I.bunch<hi]
for fi,fam in enumerate(('WAL','PSS')):
    for ai,a in enumerate('ABCD'):
        t=f[fam+a]; x.k=[]; e=0
        while e<t.num_entries:
            q=arr(x,t,['BunchNumber','detn','tof','tflash','amp','area_0'],e,min(e+1_500_000,t.num_entries)); e+=1_500_000; tt=q['tof']-q['tflash']; m=q['amp']*.0306; k=(tt>2e6)&(tt<20e6)&(q['BunchNumber']<hi)&(m>=(1.5 if fi==0 else 4)); D.append(pd.DataFrame(dict(fam=np.int8(fi),arm=np.int8(ai),ch=q['detn'][k].astype('i1'),bunch=q['BunchNumber'][k].astype('i4'),tof=q['tof'][k],t=(tt[k]/1e6).astype('f4'),amp=m[k].astype('f4'),area=(q['area_0'][k]*.0306).astype('f4'))))
            if q['BunchNumber'][-1]>=hi: break
D=pd.concat(D,ignore_index=True); D['q']=I.ppp.sum()/7e12; D.to_parquet(f'red/wall_{r}.parquet',index=False); print(r,len(I),len(D),I.ppp.sum()/7e12,f'{time.time()-t0:.0f}s {x.got/1e6:.0f} MB')
