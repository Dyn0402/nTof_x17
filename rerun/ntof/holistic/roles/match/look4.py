from common import *; import pandas as pd,numpy as np
pd.set_option('display.width',220)
for run,sub in [('run_145','stat090_0000'),('run_118','stat090_0010'),('run_79','stat090_0004')]:
    d=pd.read_parquet(f'flags2/{run}_{sub}.parquet'); o=pd.read_parquet(f'flags2/off_{run}_{sub}.parquet')
    print(run,sub,'g',[round(o[f'g{i}'].iloc[0],1) for i in range(8)],'o sd',[round(o[f'o{i}'].std(),1) for i in range(8)],'n med',[o[f'n{i}'].median() for i in range(8)])
    for i,a in enumerate('ABCD'):
        q=d[(d.matched==1)&(d.arm==i)]; print(a,len(q),'wmv>0',(q['wmv_'+a]>0).mean().round(3),'pmv>0',(q['pmv_'+a]>0).mean().round(3),'wmv q',q['wmv_'+a].quantile([.01,.05,.5]).round(1).tolist(),'pmv',q['pmv_'+a].quantile([.01,.05,.5]).round(1).tolist(),'tw',q['tw_'+a].quantile([.05,.5,.95]).round(1).tolist(),'tp',q['tp_'+a].quantile([.05,.5,.95]).round(1).tolist())
