import numpy as np,pandas as pd
C='/media/ucla/work/ntof_pass2/holistic10/room10/cache/'; H=[];K=[]
import glob
for f in('new_none_171','new_B4C_224','new_3He_141'):
    x=np.load(C+f+'.npz'); t=x['t']/1e6; e=x['p'].max(1); m=(t>1)&(t<20)&(x['kind']==1)&(e>2.5)&(e<8); T=pd.read_parquet(C+f+'_tal.parquet'); T=T[(T.kind==1)&(T.Z!=1)&(T.tb>24)&(T.tb<36)]
    # vol id -> name differs per target; take a tally from the test outputs
    v=pd.read_csv(glob.glob('/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/gamma10/run/%s_1_vols.csv'%dict(new_none_171='an',new_B4C_224='ab',new_3He_141='a3')[f])[0]).set_index('vol').name if False else None
    H.append(pd.DataFrame(dict(f=f,vol=x['vol'][m],reg=x['reg'][m],w=x['w'][m]))); K.append(T.groupby(['name']).nw.sum())
print(x.files); h=pd.concat(H); print(h.groupby(['f','vol']).w.agg(['sum','size']).sort_values('sum',ascending=False).groupby('f').head(25).to_string())
