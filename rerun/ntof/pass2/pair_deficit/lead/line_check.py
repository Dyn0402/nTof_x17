"""Gap leptons of trigger events from capsule-Al captures, per capture, by energy of the parent gamma: old library, new test, ratio."""
import glob,json,numpy as np,pandas as pd,sys
from concurrent.futures import ThreadPoolExecutor as T
def load(d):
    J=[json.load(open(f))['C'] for f in glob.glob(d+'/*.json')]; n=sum(j.get('cap.ncapture_wall_al',0) for j in J)
    with T(8) as p: L=pd.concat(p.map(lambda f:pd.read_parquet(f),sorted(glob.glob(d+'/*.parquet'))),ignore_index=True)
    return L[(L.trig_arms>0)&(L.cap=='ncapture_wall_al')],n
a,na=load('/media/ucla/work/ntof_pass2/g4_sim/same_arm/parts'); b,nb=load('parts_n'); print(a.columns.tolist()); print('captures',na,nb,'distinct events',a.groupby(['file','event']).ngroups/na*1e6,b.groupby(['file','event']).ngroups/nb*1e6,'per 1e6 captures')
E=[-1,1e-9,2,3,4,5,6,7,7.6,7.8,12]
for proc in [None]+sorted(a['process'].unique() if 'process' in a else []):
    x,y=(a,b) if proc is None else (a[a.process==proc],b[b.process==proc]); s=1 if x.gamma_E.max()<100 else 1e-3 if x.gamma_E.max()<1e5 else 1e-6
    p=np.histogram(x.gamma_E.fillna(-.5)*s,E)[0];q=np.histogram(y.gamma_E.fillna(-.5)*s,E)[0]; print(proc)
    for i in range(len(p)): print(f'  {E[i]:5.1f}-{E[i+1]:5.1f}  old {p[i]/na*1e6:7.2f} new {q[i]/nb*1e6:7.2f} +- {q[i]**.5/nb*1e6:5.2f}  ratio {q[i]/nb/(p[i]/na) if p[i] else 0:.2f}')
