"""measure.py -> meas/<acq>.pkl : per acquisition, chamber: event table (index, arm, t, intensity class) and per view the best cluster of every event (largest q, n>=1)"""
from lib import *
import sys
os.makedirs('meas',exist_ok=True); p,n=map(int,sys.argv[1:3])
for i,k in enumerate(acqs()):
    o=f'meas/{k}.pkl'
    if i%n!=p or os.path.exists(o): continue
    R={}; EV=[np.load(f'cache/{k}__{f}.npz')['evid'] for f in range(1,9)]; com=EV[0]
    for e in EV[1:]: com=np.intersect1d(com,e)
    for a in ARMS:
        D={}
        for v,feu in zip('xy',FEU[a]):
            z=load(k,feu); c=clusters(z); ix=pd.Series(np.arange(len(z['evid'])),index=z['evid']).reindex(com).to_numpy(); c=c.sort_values(['ev','n','q'],ascending=[True,False,False])
            b=c.drop_duplicates('ev').set_index('ev'); d=b.reindex(range(len(z['evid']))); d['ncl3']=c[c.n>=3].groupby('ev').size().reindex(d.index).fillna(0); d['nst']=c.groupby('ev').n.sum().reindex(d.index).fillna(0); d['nblk']=z['nblk']
            pre=z['h_a']>5*pd.Series(z['sig'],index=z['strip']).reindex(range(512)).to_numpy()[z['h_st']]; d['nhit_pre']=np.bincount(z['h_ev'][pre&(z['h_tp']>=2)&(z['h_tp']<8)],minlength=len(d)); d=d.iloc[ix].reset_index(drop=True)
            D[v]=d; R[a+v+'info']=dict(sig=float(np.median(z['sig'])),raw=float(np.median(z['raw1'])),dead=int(z['dead'].sum())+512-len(z['strip']),ns=int(z['ns']),cm=float(np.median(z['cmr'][z['dt']>25])),hits=float(D[v].nst.mean()))
        R[a]=D
    z0=np.load(f'cache/{k}__3.npz'); ix=pd.Series(np.arange(len(z0['evid'])),index=z0['evid']).reindex(com).to_numpy(); R['evid'],R['ts'],R['dt'],R['burst']=[z0[q][ix] for q in('evid','ts','dt','burst')]; R['lost']=len(z0['evid'])-len(com)
    R['F']=flags(k,R); R['set']=setting(k); pd.to_pickle(R,o); print(k,flush=True)
