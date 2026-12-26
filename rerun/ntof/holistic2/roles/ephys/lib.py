import glob,numpy as np,pandas as pd,sys
REPO='/home/dylan/PycharmProjects/nTof_x17/'; LF=pd.read_csv(REPO+'rerun/ntof/pass2/r4/cal/live_fraction.csv'); ACCF=__import__('os').environ.get('ACC',REPO+'rerun/ntof/pass2/r5/cal/acc_blocked.csv')
def live(ms,cls,pre=False):
    q=LF[LF.runs==('79-81' if pre else '82-162')]; o=np.full(len(ms),np.nan)
    for c in ('ded','par'):
        z=q[q.cls==c].sort_values('lo_ms'); m=np.asarray(cls)==c; o[m]=z.live_fraction.to_numpy()[np.digitize(np.asarray(ms)[m],z.lo_ms)-1]
    return o
def acc(ms,arm,cls,f=ACCF):
    A=pd.read_csv(f); o=np.full(len(ms),np.nan); arm=np.asarray(arm); cls=np.asarray(cls); o[arm=='B']=1.
    for (a,c),z in A.groupby(['arm','cls']):
        z=z.sort_values('lo'); m=(arm==a)&(cls==c); o[m]=z.acc.to_numpy()[np.clip(np.digitize(np.asarray(ms)[m],z.lo)-1,0,len(z)-1)]
    return o
b=lambda s:s.astype('boolean').fillna(False).to_numpy(bool)
def tracks(cols=None,runs_from=84):
    d=pd.concat([pd.read_parquet(f,columns=cols) for f in sorted(glob.glob('cache/trk/*.parquet')) if int(f.split('run_')[1].split('_')[0])>=runs_from],ignore_index=True)
    return d
def den(runs_from=84):
    d=pd.concat([pd.read_csv(f) for f in glob.glob('cache/den/*.csv')]); d=d[d.run>=runs_from]; return d
