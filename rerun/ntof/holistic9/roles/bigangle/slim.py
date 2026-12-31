import pandas as pd,numpy as np,os
o=pd.concat([pd.read_parquet(f'part_{i}.parquet') for i in range(3)],ignore_index=True); o['inn']=o.late.abs()<8
W=np.select([(o.ms<12),(o.ms<26)],[0,1],2); o['s_']=W; o['use']=~(o.pair.str.contains('D')&(W<2)); o=o[o.use]; o['near']=(o.doca<20)&((o.Vy+35).abs()<45)
# grazing: line of one track inside the gap of the other chamber (15 mm before the strips), local frame
U=dict(A=(2,1),C=(2,-1),D=(0,1),B=(0,-1)); print(o.groupby('arm2')[['p0_x2','p0_z2']].agg(['min','max']))
for a,b in ('12','21'):
    P,D=o[[f'p0_{x}{a}' for x in 'xyz']].to_numpy(float),o[[f'd_{x}{a}' for x in 'xyz']].to_numpy(float); Q,E=o[[f'p0_{x}{b}' for x in 'xyz']].to_numpy(float),o[[f'd_{x}{b}' for x in 'xyz']].to_numpy(float)
    ax=np.isin(o['arm'+b],('A','C')); n=np.where(ax,2,0); r=np.arange(len(o)); sg=np.sign(Q[r,n]); M=Q-15*E/np.abs(E[r,n])[:,None]     # track b at mid gap
    lam=(M[r,n]-P[r,n])/D[r,n]; X=P+lam[:,None]*D; lat=2-n; o['gx'+b]=X[r,lat]-M[r,lat]; o['gy'+b]=X[:,1]-M[:,1]; o['gt'+b]=D[r,lat]/np.abs(D[r,n]); o['gty'+b]=D[:,1]/np.abs(D[r,n]); w=M-P; pr=(w*D).sum(1); o['miss'+b]=np.linalg.norm(w-pr[:,None]*D,axis=1); o['lat'+b]=M[r,lat]
o[o.inn].to_parquet('in.parquet'); o[(~o.inn)&o.near&o.good].to_parquet('off.parquet'); o[o.near&o.late.isna()&o.good].to_parquet('nowall.parquet')
