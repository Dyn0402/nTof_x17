from g4 import *
d=pd.read_parquet('../../holistic5/chain/dec_nph.parquet'); d=d[(d.A==28)&d.Z.isin([13,14])].reset_index(drop=True); O=obs(d,nr=4)
d['name']=d.vol.map(V.name); d['mat']=d.vol.map(V.mat); d['w5']=O['w5']*d.w; d['b1']=O['b1']*d.w
print(d.groupby(['name','mat'])[['w5','b1']].sum().sort_values('w5',ascending=False).head(28).round(1).to_string()); print(d.groupby('Z')[['w5','b1']].sum())
d['r']=np.where(d[['g0','g1','g2','g3']].max(axis=1)>.5,'w','-'); print('both bar>0.6 and wall>.4 same event', ((d[['g0','g1','g2','g3']].max(axis=1)>.4)&(d[['p0','p1']].max(axis=1)>.6)).pipe(lambda k:(k*d.w).sum()))
g=d.groupby('arm')[['w5','b1']].sum()
