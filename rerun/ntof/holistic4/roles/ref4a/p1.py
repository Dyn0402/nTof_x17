"""p1.py <part> -- own P(wall|plastic): all late plastic pulses (32-79 ms) of holistic/trigger/pulses; every wall end pulse within +-700 ns, for four time references (stored; other bunch). -> p1_<part>.parquet: one row per leading plastic pulse, hit flag per window and per shift"""
import glob,sys,numpy as np,pandas as pd
from ntof_calorimetry import scint_cal as S
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; fs=sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f); part=int(sys.argv[1]); WN=(8,12,20,30,40,60,100,200); SH=(0,-900,900,-1700,1700,'mix')
O=[]
for n,f in enumerate(fs):
    if n%2!=part: continue
    b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)&(d.t_ns>3.1e7)]; bu=np.sort(b.bunch.unique()); d['i']=np.searchsorted(bu,d.bunch); nb=len(bu); d['k']=d.i*1e8+d.t_ns
    for a in range(4):
        A='ABCD'[a]; p=d[(d.det==a+4)]; T=[]
        for j in(1,2): q=p[p.detn==j].sort_values('k'); T.append((q.k.to_numpy(),S.plastic_MeV(q.mV.to_numpy(float),f'{A}{j}')[0],q.t_ns.to_numpy(),q.mV.to_numpy()))
        W={}
        w=d[d.det==a]
        for e in range(1,9): u=w[w.detn==e].sort_values('k'); W[e]=(u.k.to_numpy(),u.mV.to_numpy(float))
        def big(ks,mv,x,wd):
            lo=np.searchsorted(ks,x-wd); hi=np.searchsorted(ks,x+wd); o=np.zeros(len(x))
            for z in range(12): ok=lo+z<hi; jj=np.minimum(lo+z,len(ks)-1); m=ok&(mv[jj]>o); o[m]=mv[jj][m]
            return o
        for j in(0,1):
            k,E,t,mv=T[j]; ok=(E>=1.5)&(t<7.95e7)&(t>3.2e7); k0,E0,t0=k[ok],E[ok],t[ok]; r=dict(E=E0.astype('f4'),Eo=big(*T[1-j][:2],k0,45).astype('f4'),t=(t0/1e6).astype('f4'),mv=mv[ok].astype('f4'))
            # channel centres from big late pulses, stored times
            c={}
            z=k0[(E0>3)]
            for e in range(1,9):
                ks,m=W[e]; g=m>20; ks=ks[g]; i=np.clip(np.searchsorted(ks,z),1,len(ks)-1); dt=np.r_[ks[i]-z,ks[i-1]-z]; dt=dt[np.abs(dt)<60]; c[e]=np.median(dt)
            for s in SH:
                if s=='mix': x=((k0//1e8+1)%nb)*1e8+k0%1e8
                else: x=k0+s
                for wd in WN:
                    if s not in(0,) and wd in(8,12,20,30): continue
                    h=np.zeros(len(k0),bool)
                    for g in range(4):
                        u,v=big(*W[2*g+1],x+c[2*g+1],wd),big(*W[2*g+2],x+c[2*g+2],wd); h|=(u>0)&(v>0)&(u+v>S.edge(f'W{A}{g+1}'))
                    r[f'h{s}_{wd}']=h
            R=pd.DataFrame(r); R['arm']=np.int8(a); R['bar']=np.int8(j+1); R['f']=np.int16(n); R['nb']=np.int16(nb); O.append(R)
    print(n,flush=True)
pd.concat(O).to_parquet(f'p1_{part}.parquet',index=False)
