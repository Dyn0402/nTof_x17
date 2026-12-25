"""As cand.py, on the pulse cache of role trigger (trigger/pulses, 160 bunches per sub-run, per-channel ADC->mV). -> cand2/<run>_<sub>.parquet"""
import warnings; warnings.filterwarnings('ignore')
import os,glob,numpy as np,pandas as pd
from cand import cands
os.makedirs('cand2',exist_ok=True)
for f in sorted(glob.glob('../trigger/pulses/run*.parquet')):
    if 'bunches' in f: continue
    n='_'.join(os.path.basename(f)[:-8].split('_')[:4]); o=f'cand2/{n}.parquet'
    if os.path.exists(o) or not os.path.exists(f[:-8]+'.bunches.parquet'): continue
    B=pd.read_parquet(f[:-8]+'.bunches.parquet').rename(columns={'intensity_e10':'ppp'})
    d=pd.read_parquet(f); d=d[d.bunch.isin(B.bunch)]; P=pd.DataFrame(dict(fam=d.det//4,arm=d.det%4,ch=d.detn,bunch=d.bunch,tof=d.t_ns,amp=d.mV)); C=cands(P)
    T=pd.read_parquet(f'/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_{n}.parquet'); T=T[(T.is_flash==0)&(T.matched==1)&T.bunch.isin(B.bunch)]
    TT={b:np.sort(g.to_numpy('f8')) for b,g in T.groupby('bunch').t_pred_ns}; r=[]
    big=C[(C[[f's{i}' for i in range(4)]].max(axis=1)>50)&(C[['p1','p2']].max(axis=1)>200)&(C.tof>20e6)]; off={}
    def near(b,t):
        q=TT[b]; i=np.clip(np.searchsorted(q,t),1,len(q)-1); return np.where(np.abs(q[i]-t)<np.abs(q[i-1]-t),i,i-1)
    for a in range(4):
        x=np.concatenate([TT[b][near(b,c.tof.to_numpy())]-c.tof.to_numpy() for b,c in big[big.arm==a].groupby('bunch') if b in TT and len(TT[b])>1]); x=x[np.abs(x)<2000]; h,e=np.histogram(x,np.arange(-2000,2001,20)); m=e[h.argmax()]+10; off[a]=np.median(x[np.abs(x-m)<40])
    for (b,a),c in C.groupby(['bunch','arm']):
        if b not in TT or len(TT[b])<2: continue
        q=TT[b]; t=c.tof.to_numpy()+off[a]; i=near(b,t); i2=np.searchsorted(q,t-300)-1
        r.append(c.assign(t=t/1e6,dt=q[i]-t,since=np.where(i2>=0,t-q[np.maximum(i2,0)],np.nan)/1e3,since4=np.where(i2>=3,t-q[np.maximum(i2-3,0)],1e9)/1e3,tfirst=q[0]/1e6,tlast=q[-1]/1e6,itr=i))
    C=pd.concat(r,ignore_index=True).merge(B[['bunch','ppp']],on='bunch'); C['run']=int(n.split('_')[1]); C['sub']=n; C.to_parquet(o,index=False); print(n,len(P),len(C),{k:round(float(v),1) for k,v in off.items()},'trig',len(T),flush=True)
