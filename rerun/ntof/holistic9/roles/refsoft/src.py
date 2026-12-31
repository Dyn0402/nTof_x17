import numpy as np,pandas as pd,glob
d=pd.concat([pd.read_csv(f) for f in glob.glob('/media/ucla/work/ntof_pass2/holistic2/protons/bct/beam_intensity_2026*.csv')]).sort_values('unix_ts').drop_duplicates('unix_ts'); T=d.unix_ts.to_numpy(); Q=d.intensity_e10.to_numpy()/700; print('raw',len(T),'last',T[-1])
u=np.histogram(Q,[-1,.005,.02,.1,.3,.45,.7,1,1.4]); print(u[0])
g=np.diff(T); print('gaps in log >60s',[(round(T[i]),round(g[i])) for i in np.flatnonzero(g>60)][:20])
b=Q>.02; tb,qb=T[b],Q[b]
z=np.load('w.npz'); S=z['S']; s2=np.load('../../holistic5/ref5b/src.npz')['S']; S=np.concatenate([S[:,:3],s2]); S=S[S[:,1]>.02]; S=S[np.argsort(S[:,0])]
j=np.clip(np.searchsorted(tb,S[:,0]),1,len(tb)-1); 
for off in np.arange(-3,3.01,.1):
    j=np.clip(np.searchsorted(tb,S[:,0]+off),1,len(tb)-1); dd=np.minimum(abs(tb[j]-S[:,0]-off),abs(tb[j-1]-S[:,0]-off)); k=(dd<.06).mean()
    if k>.3: print('off',round(off,2),k)
