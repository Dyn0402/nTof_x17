"""cross.py -- band crossing (tan = 0) in the y and x view, for the B4C runs and for 3He pass-2 runs as control. No angle scale enters. Line of q = -tan*L against the strip position v, Huber on residuals, iterated cut +-W mm; bootstrap error.
y: true height (+y up). x: position along the strip direction turned into hall x (A and C both measure x). -> cross.csv"""
import sys,glob,os; sys.path.insert(0,'/tmp/fd_repo'); import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from sept26_prelim_analysis import build_tracks as BT, source_imaging as SI
from ntof_tracking.reco import geometry as G
TR=SI.transforms('run_79'); L=239.4
def prep(d,arm):
    d=BT.local_and_global(d,TR[f'mx17_{arm}'],k=1.); return d
def line(v,q,W,it=8,start=None):
    s,c=start or (-.7,-.7*30); 
    for w in [250,180]+[W]*it:
        m=np.abs(q-(c+s*v))<w
        if m.sum()<15: return np.nan,np.nan,0
        r=q[m]-(c+s*v[m]); h=1/np.maximum(1,np.abs(r)/(w/3)); s,c=np.polyfit(v[m],q[m],1,w=np.sqrt(h))
    return -c/s,-s,m.sum()
def cross(d,arm,view,W=90,nb=200,seed=1):
    v=d['y_local' if view=='y' else 'x_local'].to_numpy(); t=d['tany' if view=='y' else 'tanx'].to_numpy(); q=-t*L; ok=np.isfinite(v)&np.isfinite(q)&(np.abs(t)<.9); v,q=v[ok],q[ok]
    if len(v)<30: return {}
    a,s,n=line(v,q,W); g=np.random.default_rng(seed); b=[line(v[i],q[i],W)[0] for i in (g.integers(0,len(v),len(v)) for _ in range(nb))]; b=np.array(b); e=(np.nanpercentile(b,84)-np.nanpercentile(b,16))/2; tr=TR[f'mx17_{arm}']
    if view=='x': p=tr.local_to_global(np.array([a]),np.array([0.]),np.array([0.]))[0]; g_=p[0]
    else: g_=tr.local_to_global(np.array([0.]),np.array([a]),np.array([0.]))[0][1]
    return dict(arm=arm,view=view,cross=g_,err=e,scale=s,n=n,ntot=len(v),mean_tan=np.median(t[ok]))
def sel(d,view): z=view; return d[d[z+'_ok'].astype(bool)&d[z+'_slope_reliable'].astype(bool)&d[z+'_quality_ok'].astype(bool)&~d.spark.astype(bool)&~d[z+'_isochronous'].astype(bool)&(d[z+'_n_strips']>=3)]
if __name__=='__main__':
    O=[]
    for arm in 'AC':
        c=pd.concat([pd.read_parquet(f) for s in('0000','0001') for f in sorted(glob.glob(f'/media/ucla/work/ntof_pass2/stage2/run_79/stat090_{s}/{arm}/*_{arm}.parquet'))]); tt=pd.concat([pd.read_parquet(f'/media/ucla/work/ntof_pass2/triggers/triggers_run_79_stat090_{s}.parquet',columns=['event_id','t_since_flash_ns']).assign(sub=s) for s in('0000','0001')]) if 0 else None
        S=[('3He run_79',prep(c,arm))]
        fs=[f for f in glob.glob(f'outg/*_{arm}.parquet')]; 
        if fs:
            b=[]
            for f in fs:
                k=os.path.basename(f)[:-len(f'_{arm}.parquet')].split('+')[0]; t=pd.read_parquet(f'times_{k}.parquet').drop_duplicates('event_id'); b.append(pd.read_parquet(f).merge(t[['event_id','t_ms']],on='event_id',how='left'))
            b=prep(pd.concat(b),arm); S+=[('B4C >1 ms',b),('B4C 6-30 ms',b[b.t_ms>6]),('B4C 1-8 ms',b[b.t_ms<8])]
        for nm,d in S:
            for view in 'yx':
                for W in(60,90,130): r=cross(sel(d,view),arm,view,W); O.append(dict(sample=nm,W=W,**r))
    O=pd.DataFrame(O); O.to_csv('cross.csv',index=False); print(O.round(2).to_string())
