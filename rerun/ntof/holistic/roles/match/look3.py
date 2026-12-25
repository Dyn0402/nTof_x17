from common import *; import pandas as pd,numpy as np
pd.set_option('display.width',220)
WE=dict(A=26,B=35,C=38,D=37);PE=dict(A=112,B=136,C=151,D=130)
def tab(d,fr=.85,w=12):
    r={}
    for pre in('','c_'):
        any_=np.zeros(len(d),bool);W=any_.copy();P=any_.copy()
        for a in'ABCD':
            wo=(d[f'{pre}wmv_{a}']>fr*WE[a])&(d[f'{pre}tw_{a}'].abs()<w); po=(d[f'{pre}pmv_{a}']>fr*PE[a])&(d[f'{pre}tp_{a}'].abs()<w); any_|=wo&po;W|=wo;P|=po
        r[pre+'both']=any_.mean();r[pre+'wall']=W.mean();r[pre+'plas']=P.mean(); r[pre+'none']=(~W&~P).mean()
    return r
bt=pd.read_parquet('bunch_all.parquet')[['run','subrun','ntof_run','bunch','intensity_e10']]
R=[]
for run,sub in subruns()[::10]:
    d=pd.read_parquet(f'flags2/{run}_{sub}.parquet').merge(bt[(bt.run==run)&(bt.subrun==sub)],on=['ntof_run','bunch'])
    for ded in(0,1):
        for m in(0,1):
            q=d[((d.intensity_e10>600)==ded)&(d.matched==m)]
            for w in(12,20): R.append(dict(run=run,ded=ded,m=m,w=w,n=len(q),**{k:v*len(q) for k,v in tab(q,w=w).items()}))
R=pd.DataFrame(R).groupby(['w','ded','m']).sum(numeric_only=True); print(R.div(R.n,axis=0).assign(n=R.n).round(4).to_string())
Q=R.groupby(['w','ded']).sum(); print(Q.div(Q.n,axis=0).assign(n=Q.n).round(5).to_string())
