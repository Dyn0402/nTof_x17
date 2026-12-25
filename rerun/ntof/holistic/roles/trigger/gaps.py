"""gaps.py -- do the late 'emulated but not recorded' triggers sit in gaps of the DREAM event number?"""
import pandas as pd,numpy as np,glob,os,warnings; warnings.filterwarnings('ignore')
from busy import times,H0
C=pd.read_parquet('late_cand.parquet'); C['m']=~C.hit; R=[]; GT=[]
for f in sorted(glob.glob('cand/*.parquet')):
    n=os.path.basename(f)[:-8]; run=int(n.split('_')[1]); E=pd.read_parquet(H0+f'match/slimev/{n}_events.parquet').sort_values('eventId'); off=times(n)
    B=pd.read_parquet(f'pulses/{n}.bunches.parquet').bunch; c=C[(C.run==run)&C.bunch.isin(B)&(C.t>30e6)]; D=E.bunch.to_numpy()*1e9+np.maximum(E.t_pred_ns.to_numpy(),0); x=E.eventId.to_numpy()
    o=np.argsort(D); D=D[o]; x=x[o]; k=c.bunch.to_numpy()*1e9+c.t.to_numpy()-off[c.arm.to_numpy()]
    if '79' in n.split('_')[1] and len(c)==0: continue
    j=np.clip(np.searchsorted(D,k),1,len(D)-1); gap=(x[j]-x[j-1])>1; m=c.m.to_numpy(); R.append(dict(n=n,miss=m.sum(),miss_in_gap=(m&gap).sum(),allgap=((x[1:]-x[:-1])>1).sum()))
    s=(np.diff(x)>1)&(D[1:]//1e9==D[:-1]//1e9); tt=(D[1:]%1e9)[s]/1e6; al=(D[1:]%1e9)/1e6; b=[0,2,4,8,12,16,25,30,40,55,80]; GT.append(np.stack([np.histogram(tt,b)[0],np.histogram(al,b)[0]]))
R=pd.DataFrame(R); print(R.to_string()); print('total miss',R.miss.sum(),'in gap',R.miss_in_gap.sum()); g=sum(GT); print('gap rate per event vs time',(100*g[0]/g[1]).round(2),b)
