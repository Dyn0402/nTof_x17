"""Beam-off (run_149, n_TOF 224678-224687) full trees, wall/plastic/liquid -> cosmics_<ntof>.parquet candidates (same emulation as cand.py) with liquid. args: ntof runs"""
import warnings; warnings.filterwarnings('ignore')
import sys,time,numpy as np,pandas as pd
from xv import *; from cand import cands
for nt in sys.argv[1:]:
    t0=time.time(); x,f=opn(int(nt)); D=[]; nb=f['PKUP'].num_entries if 'PKUP' in f else f['index'].num_entries
    for fi,fam in enumerate(('WAL','PSS','LIQ')):
        for ai,a in enumerate('ABCD'):
            t=f[fam+a]; x.k=[]; n=t.num_entries
            for s in range(0,n,8_000_000):
                q=arr(x,t,['BunchNumber','detn','tof','amp','area_0'],s,min(n,s+8_000_000)); m=q['amp']*.0306; k=(q['tof']>.9e6)&(q['tof']<79e6)&((fi!=1)|(m>=20)); D.append(pd.DataFrame(dict(fam=np.int8(fi),arm=np.int8(ai),ch=q['detn'][k].astype('i1'),bunch=q['BunchNumber'][k],tof=q['tof'][k],amp=m[k].astype('f4'),area=(q['area_0'][k]*.0306).astype('f4'))))
    P=pd.concat(D); nb=f['index'].num_entries; C=cands(P[P.fam<2]); C['nb']=nb; C['ntof']=int(nt); L=P[P.fam==2]; kl={a:np.sort(L[L.arm==a].bunch.to_numpy('f8')*1e9+L[L.arm==a].tof.to_numpy()) for a in range(4)}; la={a:L[L.arm==a].assign(k=lambda d:d.bunch*1e9+d.tof).sort_values('k').amp.to_numpy() for a in range(4)}
    C['l']=0.
    for a in range(4):
        m=(C.arm==a).to_numpy(); k=C.bunch[m].to_numpy('f8')*1e9+C.tof[m].to_numpy(); i=np.searchsorted(kl[a],k-80); ii=np.minimum(i,max(len(kl[a])-1,0)); C.loc[m,'l']=np.where((i<len(kl[a]))&(kl[a][ii]<k+120),la[a][ii],0) if len(kl[a]) else 0
    C.to_parquet(f'cosmics_{nt}.parquet',index=False); w=C[['s0','s1','s2','s3']].max(axis=1); print(nt,nb,len(P),len(C),((w>30)&(C[['p1','p2']].max(axis=1)>140)).sum()/nb/.0781,'Hz',f'{time.time()-t0:.0f}s {x.got/1e6:.0f}MB',flush=True)
