import numpy as np,pandas as pd
E=pd.read_parquet('cache/hv.parquet',columns=['t','run','sub','B_d_v0','B_d_vmon','B_d_imon','B_r_vmon','B_r_imon','A_d_vmon','A_d_imon','C_d_vmon','C_d_imon','D_d_vmon','D_d_imon']); t=E.t.to_numpy()
for r in (3,9,30,53,116,147):
    e=E[E.run==r]; i=np.where((e.B_d_imon>0.1)&(e.B_d_v0==e.B_d_v0.median()))[0][:3]
    for k in i[:3]: print(r); print(e.iloc[max(k-3,0):k+6][['t','B_d_v0','B_d_vmon','B_d_imon','B_r_vmon','B_r_imon','A_d_vmon','D_d_vmon']].assign(t=lambda x:x.t-x.t.iloc[0]).round(3).to_string())
# other chambers dips at stable settings
for a in 'ACD':
    v=E[f'{a}_d_vmon']; m=v.rolling(601,center=True).median(); print(a,'dips >1 V at stable',((m-v)>1).sum(),((m-v)>5).sum(), 'imon off-median by >=.04',((E[f'{a}_d_imon']-E[f'{a}_d_imon'].rolling(601,center=True).median()).abs()>.035).sum())
v=E.B_d_vmon; m=v.rolling(601,center=True).median(); print('B',((m-v)>1).sum(),((m-v)>5).sum())
