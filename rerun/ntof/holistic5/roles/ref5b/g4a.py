import numpy as np,pandas as pd
d=pd.read_parquet('../chain/dec_nph.parquet'); d=d[(d.A==28)&d.Z.isin([13,14])]
for z in(13,14):
    q=d[d.Z==z]; m=q[['p0','p1']]; print(z,'w sum >.6',(((m>.6).sum(1))*q.w).sum().round(1),'>1',(((m>1).sum(1))*q.w).sum().round(1),'>1.8',(((m>1.8).sum(1))*q.w).sum().round(1))
import glob,uproot
f='/media/ucla/work/ntof_pass2/holistic3/room/eos/nplate/nph_th_000_clu.root'; t=uproot.open(f)['clu']; print(t.keys()); a=t.arrays(['ev','t','Z','A','kind','p','l'],library='np'); k=(a['kind']==3)&(a['A']==28); i=np.flatnonzero(k)[:8]
for j in i: print({c:a[c][j] for c in a})
q=d[(d.p0>1.9)|(d.p1>1.9)]; print(q[['Z','p0','p1','g0','g1','vol','arm','x','y','z','w']].head(12).to_string())
