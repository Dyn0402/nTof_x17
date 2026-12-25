import pandas as pd,numpy as np,glob
from busy import times
H='/media/ucla/work/ntof_pass2/holistic/match/'
Z=pd.read_parquet('zero.parquet')
for n in ['run_135_stat090_0000_224664','run_118_stat090_0001_224641']:
    r=n.split('_'); s='_'.join(r[:4]); C=pd.read_parquet(f'cand/{n}.parquet'); off=times(n); a=C.arm.to_numpy(); k=np.sort(C.bunch*1e9+C.t-off[a]); B=pd.read_parquet(f'pulses/{n}.bunches.parquet').bunch
    z=Z[(Z.run==int(r[1]))&(Z['sub']==r[2]+'_'+r[3])&(Z.ntof==int(r[4]))&Z.bunch.isin(B)]; q=(z.bunch*1e9+z.t_ms*1e6).to_numpy(); j=np.clip(np.searchsorted(k,q),1,len(k)-1); d=np.where(abs(k[j]-q)<abs(k[j-1]-q),k[j]-q,k[j-1]-q); print(n,len(q),'cand-zero ns',np.histogram(d,[-1e9,-1e4,-1000,-300,-100,-60,-30,0,30,60,100,300,1000,1e4,1e9]))
    T=pd.read_parquet(H+f'alltrig/{s}.parquet').drop_duplicates('eventId'); E=pd.read_parquet(H+f'slimev/{n}_events.parquet'); M=T.merge(E,on='eventId').sort_values('eventId'); M=M[M.bunch.isin(B)]; same=np.diff(M.bunch)==0; x=np.diff(M.ts)[same]*10.-np.diff(M.t_dream_ns)[same]; y=np.diff(M.ts)[same]*10.-np.diff(M.t_pred_ns)[same]; print('ts vs t_dream diff pct',np.percentile(x,[0.1,1,16,50,84,99,99.9]),'vs t_pred',np.percentile(y,[.1,1,16,50,84,99,99.9]).round(1))
    w=abs(d)>300; i=z[w].head(5); print(i.to_string()); print(T[T.eventId.isin(np.r_[i.eventId.iloc[0]-1:i.eventId.iloc[0]+2])]); print('burst position fraction of bad',np.histogram(z.t_ms[w],[0,20,30,40,60,80]),np.histogram(z.t_ms[~w],[0,20,30,40,60,80])[0]); print('gap to previous event ms bad/good', z[w].t_ms.median(), z[~w].t_ms.median())
