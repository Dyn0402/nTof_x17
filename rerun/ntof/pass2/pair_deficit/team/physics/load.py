import glob, numpy as np, pandas as pd, os
G='/media/ucla/work/ntof_pass2/g4_sim/same_arm/parts'; H=os.path.dirname(os.path.abspath(__file__))
def leptons(minw=0):
    c=H+'/leptons_arms23.parquet'
    if not os.path.exists(c):
        L=[]
        for p in sorted(glob.glob(G+'/*.parquet')):
            d=pd.read_parquet(p); L.append(d)
        L=pd.concat(L,ignore_index=True)
        for arm in range(4):   # rotation from global to local, fitted
            g=L.arm==arm; X=np.c_[L.gx0[g],L.gy0[g],L.gz0[g],np.ones(g.sum())].astype(float); Y=np.c_[L.u0[g],L.v0[g],L.w0[g]].astype(float)
            M,*_=np.linalg.lstsq(X,Y,rcond=None); d=np.c_[L.px0[g],L.py0[g],L.pz0[g]]@M[:3]
            L.loc[g,'du'],L.loc[g,'dv'],L.loc[g,'dw']=d[:,0],d[:,1],d[:,2]
        L['tu'],L['tv']=L.du/L.dw,L.dv/L.dw; L['span']=L.w_max-L.w_min
        L['eid']=L.file.str[-3:].astype(int)*10**7+L.event
        L=L[L.span>=5].reset_index(drop=True); L.to_parquet(c)
    return pd.read_parquet(c)
