"""index.py -- the n_TOF `index` tree (all bunches: date, protons) of every n_TOF run used -> ntof_index.parquet; then beam bunches without a joined DREAM burst -> gaps.csv"""
from common import *; import pandas as pd,numpy as np,uproot
if not os.path.exists('ntof_index.parquet'):
    R=[]
    for nt in range(224570,224719):
        for p in (f'/eos/experiment/ntof/processing/official/done/run{nt}.root',f'/eos/experiment/ntof/processing/official/completed/{nt}/run{nt}_0001.root',f'{EOS.replace("july_beam","reproc")}/prod_v12/{nt}/completed/{nt}/run{nt}_0001.root'):
            try: t=uproot.open(XF(p))['index']; k=t.keys(); a=t.arrays([c for c in('BunchNumber','PulseIntensity','Date','Time','psTime') if c in k],library='pd'); break
            except Exception as e: a=None
        if a is None: print('none',nt); continue
        if nt==224572: print(k,len(a))
        a['ntof_run']=nt; R.append(a.drop_duplicates('BunchNumber'))
    pd.concat(R).to_parquet('ntof_index.parquet')
X=pd.read_parquet('ntof_index.parquet'); print(X.describe().T)
B=pd.read_parquet('bursts.parquet'); J=B[B.bunch.notna()]; J=J.assign(nt=J.nt.astype(int),bn=J.bunch.astype(int)); r=[]
for (run,sub,nt),q in J.groupby(['run','subrun','nt']):
    x=X[(X.ntof_run==nt)&X.BunchNumber.between(q.bn.min(),q.bn.max())]; m=x[~x.BunchNumber.isin(q.bn)]; b=m[m.PulseIntensity>1e12]; r.append((run,sub,nt,len(x),len(m),len(b),x.PulseIntensity.sum(),b.PulseIntensity.sum()))
G=pd.DataFrame(r,columns='run subrun ntof_run n_bunch n_missing n_missing_beam p_all p_missing'.split()); G.to_csv('gaps.csv',index=False); print(G[['n_bunch','n_missing','n_missing_beam','p_all','p_missing']].sum()); print(G.sort_values('n_missing_beam',ascending=False).head(12).to_string())
