import numpy as np,pandas as pd,glob
d=pd.concat([pd.read_csv(f) for f in glob.glob('/media/ucla/work/ntof_pass2/holistic2/protons/bct/beam_intensity_2026*.csv')]).sort_values('unix_ts').drop_duplicates('unix_ts'); T=d.unix_ts.to_numpy(); Q=d.intensity_e10.to_numpy()/700; b=Q>.02; T=T[b]-.8; Q=Q[b]
z=np.load('w.npz'); S=z['S']; s2=np.load('../../holistic5/ref5b/src.npz')['S']; S=np.concatenate([S[:,:3],s2]); S=S[S[:,1]>.02]; S=S[np.argsort(S[:,0])]
j=np.clip(np.searchsorted(S[:,0],T),1,len(S)-1); m=np.minimum(abs(S[j,0]-T),abs(S[j-1,0]-T))<.06; np.savez('log.npz',T=T,Q=Q,m=m)
k=(T>S[0,0])&(T<S[-1,0]); print('log pulses in range',k.sum(),'in DAQ lists',m[k].sum(),'Q share',Q[k&m].sum()/Q[k].sum())
# segments of unmatched
i=np.flatnonzero(k); mm=m[i]; ch=np.flatnonzero(np.diff(mm.astype(int)))+1; seg=np.split(np.arange(len(i)),ch); L=[(T[i[s[0]]],T[i[s[-1]]],len(s),Q[i[s]].sum()) for s in seg if not mm[s[0]]]; L=pd.DataFrame(L,columns=['a','b','n','q']); L['dur']=L.b-L.a; print(pd.cut(L.n,[0,1,3,10,30,100,300,1000,1e5]).value_counts(sort=False)); print(L.groupby(pd.cut(L.n,[0,1,3,10,30,100,300,1000,1e5]),observed=False).q.sum())
r=z['run']; t=z['t']; O=[]
for x in np.unique(r):
    tt=t[(r==x)&(t>1e6)]
    if len(tt)<40: continue
    a,c=np.searchsorted(T,[tt.min(),tt.max()]); O.append((x,len(tt),pd.to_datetime(tt.min(),unit='s').strftime('%m-%d %H:%M'),(tt.max()-tt.min())/60,c-a,m[a:c].sum()))
print(pd.DataFrame(O,columns=['run','n','start','min','log','daq']).round(1).to_string())
big=L[L.n>100]; big=big.assign(A=pd.to_datetime(big.a,unit='s').dt.strftime('%m-%d %H:%M'),B=pd.to_datetime(big.b,unit='s').dt.strftime('%m-%d %H:%M')); print(big[['A','B','n','q','dur']].to_string())
