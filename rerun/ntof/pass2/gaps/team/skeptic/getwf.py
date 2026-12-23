"""stage decoded FEU files of line events from EOS, keep W (512x20, pedestal+CM subtracted) of those events, delete the file.
   getwf.py D|AC start step max   (bench xrootd env must provide XRootD through a subprocess)"""
import sys,os,subprocess,numpy as np,pandas as pd
sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17']
from wft import io as wio
mode,a,st,mx=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
L=pd.read_parquet('/media/ucla/work/ntof_pass2/d239/lines/'+('bd_lines' if mode=='D' else 'lines')+'.parquet');L['run']=L.run.astype(str).str.replace('run_','').astype(int)
if mode!='D':L=L[L.run==149]
g=L.groupby(['run','subrun','tag']).size().sort_values(ascending=False,kind='stable').index[:mx][a::st]
F={'D':[('D','x',1),('D','y',2)],'AC':[('A','x',3),('A','y',4),('C','x',7),('C','y',8)]}[mode]
reg=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv')
for r,s,t in g:
    q=reg[(reg.run==r)&(reg.subrun==s)&(reg.tag==t)].iloc[0];ev=set(L[(L.run==r)&(L.subrun==s)&(L.tag==t)].event_id.astype(int))
    for arm,p,feu in F:
        feu=int(q[f'feu_{p}_{arm}']);out=f'wf/{arm}{p}_{r}_{s}_{t}.npz'
        if os.path.exists(out):continue
        fn=f'Mx17_{s}_datrun_{t}_{feu:02d}.root';lo=f'tmp/{fn}'
        d=subprocess.run([os.path.expanduser('~/.venvs/xrd/bin/python'),'cp.py',f'root://eospublic.cern.ch//eos/experiment/ntof/data/x17/july_beam/runs/run_{r}/{s}/decoded_root/{fn}',os.path.abspath(lo)],capture_output=True,text=True)
        if not os.path.exists(lo):print('FAIL',fn,d.stdout[-200:],d.stderr[-200:],flush=True);continue
        try:
            R=wio.FeuReader(lo);E=[(e,W.astype(np.float16)) for e,_,W in R.iter_events(ev)]
            np.savez_compressed(out,eid=np.array([e for e,_ in E]),W=np.array([w for _,w in E]),noise=R.noise)
        except Exception as x:print('ERR',fn,x,flush=True)
        os.remove(lo)
    print(r,s,t,len(ev),flush=True)
