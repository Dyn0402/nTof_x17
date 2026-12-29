"""t1.py -- late (>=45 ms) plastic pulses of 3-9 MeV of 36 production sub-runs: wall activity in front at any amplitude. For every group each END is searched on its own (+-15 ns of its own offset, no both-ends condition), at the true time and at 6 shifted times. -> t1.parquet"""
import glob,numpy as np,pandas as pd,scint_cal as SC,sys
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; fs=sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f); k0=int(sys.argv[1]); O=[]; SH=(0,100,-100,200,-200,300,-300)
def best(ks,m,kt,w=15):   # largest amplitude within w
    i=np.searchsorted(ks,kt-w); j=np.searchsorted(ks,kt+w); o=np.zeros(len(kt),'f4')
    for n in range(3): ok=i+n<j; o[ok]=np.maximum(o[ok],m[np.minimum(i[ok]+n,len(m)-1)])
    return o
for n,f in enumerate(fs):
    if n%2!=k0: continue
    b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)&(d.t_ns>1e6)]; d['k']=(d.bunch-d.bunch.min()).astype('f8')*1e8+d.t_ns
    for a in range(4):
        A='ABCD'[a]; w=d[d.det==a]; W={}
        for e in range(1,9): u=w[w.detn==e].sort_values('k'); W[e]=(u.k.to_numpy(),u.mV.to_numpy())
        p=d[(d.det==a+4)&(d.t_ns>25e6)].copy(); p['E']=np.where(p.detn==1,SC.plastic_MeV(p.mV,A+'1')[0],SC.plastic_MeV(p.mV,A+'2')[0]); p=p.sort_values('k').reset_index(drop=True); L=p[p.E>.6]
        q=p[(p.E>=2)&(p.E<14)].reset_index(drop=True); r=pd.DataFrame(dict(f=n,arm=a,bar=q.detn,t=q.t_ns/1e6,E=q.E)); r['Eo']=0.; bu=q.bunch.to_numpy()
        for bb in(1,2):
            o=p[p.detn==3-bb]; m=(q.detn==bb).to_numpy(); r.loc[m,'Eo']=best(o.k.to_numpy(),o.E.to_numpy().astype('f4'),q.k.to_numpy()[m],12)
        for e in range(1,9):      # offset of every end to every bar from pulses > 60 mV, 2 ns bins peak then median
            c=np.zeros(len(q))
            for bb in(1,2):
                m=(q.detn==bb).to_numpy(); ks,mv=W[e]; s=mv>25; kk=ks[s]; j=np.clip(np.searchsorted(kk,q.k.to_numpy()[m]),1,len(kk)-1); x=np.r_[kk[j]-q.k.to_numpy()[m],kk[j-1]-q.k.to_numpy()[m]]; x=x[np.abs(x)<60]; h,ed=np.histogram(x,np.arange(-60,61,4)); z=ed[h.argmax()]+2; off=np.median(x[np.abs(x-z)<6]) if h.sum()>20 else 0; c[m]=off
            r[f'o{e}']=c.astype('f4')
            for i,sh in enumerate(SH): r[f'm{e}_{i}']=best(W[e][0],W[e][1],q.k.to_numpy()+c+sh)
        O.append(r)
    print(f[-30:],flush=True)
pd.concat(O).to_parquet(f't1_{k0}.parquet',index=False)
