"""Full n_TOF pulse trees of NB consecutive bunches of one DREAM sub-run -> pulses/<run>_<sub>.parquet + _bunch.parquet
args: run subrun NB. Keeps t = tof-tflash in (0.9,79) ms; plastics >= 20 mV, wall and liquid all. fam 0 wall 1 plastic 2 liquid."""
import sys,os,time,numpy as np,pandas as pd
from xv import *
run,sub,NB=sys.argv[1],sys.argv[2],int(sys.argv[3]); os.makedirs('pulses',exist_ok=True); out=f'pulses/{run}_{sub}'
if os.path.exists(out+'.parquet'): sys.exit()
m=pd.read_csv('submap.csv',dtype=str); nt=m[(m.run==run)&(m.subrun==sub)].ntof_runs.iloc[0]; assert ';' not in nt
T=pd.read_parquet(f'/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_{run}_{sub}.parquet'); bs=np.sort(T[(T.bunch>0)&(T.matched==1)].bunch.unique()); k=max(0,len(bs)//2-NB//2); bs=bs[k:k+NB]; lo,hi=bs[0],bs[-1]
t0=time.time(); x,f=opn(int(nt)); D=[]
def find(t,v):
    b=t['BunchNumber']; a,c=0,t.num_entries
    while a<c:
        m=(a+c)//2
        if b.array(library='np',entry_start=m,entry_stop=m+1)[0]<v: a=m+1
        else: c=m
    return a
def guess(t,v):  # narrow first by basket
    return find(t,v)
for fi,fam in enumerate(('WAL','PSS','LIQ')):
    for ai,a in enumerate('ABCD'):
        t=f[fam+a]; x.k=[]; e0,e1=find(t,lo),find(t,hi+1); cols=['BunchNumber','detn','tof','tflash','amp','area_0','fwhm','pileup1']+(['afast'] if fam=='LIQ' else [])
        for s in range(e0,e1,8_000_000):
            q=arr(x,t,cols,s,min(e1,s+8_000_000)); tt=q['tof']-q['tflash']; k=(tt>.9e6)&(tt<79e6)
            if fam=='PSS': k&=q['amp']*.0306>=20
            D.append(pd.DataFrame(dict(fam=np.int8(fi),arm=np.int8(ai),ch=q['detn'][k].astype('i1'),bunch=q['BunchNumber'][k].astype('i4'),tof=q['tof'][k],t=(tt[k]/1e6).astype('f4'),amp=(q['amp'][k]*.0306).astype('f4'),area=(q['area_0'][k]*.0306).astype('f4'),fwhm=q['fwhm'][k].astype('f4'),pu=q['pileup1'][k].astype('i1'),afast=q['afast'][k].astype('f4') if fam=='LIQ' else np.float32(0))))
P=pd.concat(D,ignore_index=True)
i=f['index'].arrays(['BunchNumber','PulseIntensity'],library='np'); B=pd.DataFrame(dict(bunch=i['BunchNumber'],ppp=i['PulseIntensity'])); B=B[(B.bunch>=lo)&(B.bunch<=hi)]; B['ntof']=int(nt); B.to_parquet(out+'_bunch.parquet'); P.to_parquet(out+'.parquet',index=False)
print(run,sub,nt,lo,hi,len(P),P.groupby(['fam','arm']).size().to_numpy()/len(B),f'{time.time()-t0:.0f}s {x.got/1e6:.0f}MB',flush=True)
