"""beta_ke.py -- true beta energy (origin_ke of the e- whose parent is the primary 12B ion) of every event with hits in the moved-pose 12B sample -> beta_ke.parquet (job,event,ke)"""
import sys,glob,os; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic/calo']; sys.path+=glob.glob(os.path.expanduser('~/.venvs/xrd/lib/python3*/site-packages'))
import xf2 as xio,uproot,numpy as np,pandas as pd,re
from XRootD import client
D='/eos/experiment/ntof/data/x17/full_sim'; fs=client.FileSystem('root://eospublic.cern.ch'); O=[]
S='pose1225_b12_moved'; st,l=fs.dirlist(D+'/'+S); n=sorted(e.name for e in l if e.name.endswith('.root')); print(n,flush=True); jobs=[pd.read_parquet(f).job.iloc[0] for f in glob.glob('../../holistic/calo/sim/b12m_*.parquet')]; print(jobs,flush=True)
for x in n:
    j=int(re.search(r'job(\d+)',x)[1])
    if j not in jobs: continue
    X=xio.XF(f'root://eospublic.cern.ch/{D}/{S}/{x}'); t=uproot.open(X)['HitTree']; C=['eventID','parentID','particle','origin_ke']; N=t.num_entries; print(x,N,X.n/1e9,flush=True)
    for s in range(0,N,4000000):
        e=min(s+4000000,N); xio.pre(X,t,C,s,e); a=t.arrays(['eventID','parentID','origin_ke'],library='np',entry_start=s,entry_stop=e); k=a['parentID']==1
        p=t['particle'].array(library='ak',entry_start=s,entry_stop=e)[k]; import awkward as ak; q=ak.to_numpy(p=='e-'); O.append(pd.DataFrame(dict(job=j,event=a['eventID'][k][q],ke=a['origin_ke'][k][q])).groupby(['job','event']).ke.max().reset_index()); print(s,len(O[-1]),flush=True) if s%20000000==0 else None
d=pd.concat(O).groupby(['job','event']).ke.max().reset_index(); d.to_parquet('beta_ke.parquet',index=False); print(len(d),d.ke.describe())
