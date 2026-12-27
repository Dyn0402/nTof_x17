import numpy as np,pandas as pd,sys,glob
from wft import io as wio
from rerun.ntof.ringing import live_cm as L
L.install(); feu=int(sys.argv[1]); z=np.load(f'state/run_145_stat090_0000_260805_14H06_000_{feu}.npz') if feu==3 else None
f=glob.glob(f'/media/ucla/work/ntof_pass1/runs/run_145/stat090_0000/decoded_root/*_260805_14H06_000_{feu:02d}.root')[0]
t=pd.read_parquet('/media/ucla/work/ntof_pass2/triggers/triggers_run_145_stat090_0000.parquet',columns=['tag','event_id','intensity_e10','has_beam','in_bunch','t_since_flash_ns']); t=t[(t.tag=='260805_14H06_000')&t.has_beam&t.in_bunch].set_index('event_id'); ms=t.t_since_flash_ns/1e6
r=wio.FeuReader(f)
def go(ids):
    R=[];F=[]
    for e,_,W,raw in r.iter_events(set(ids),with_raw=True):
        X=raw.T.astype(np.float32); b=X.reshape(20,8,64); 
        # neighbour difference: common mode of the two cancels to first order, no pedestal or common mode needed
        d=X[:,2:]-(X[:,1:-1]*0+X[:,:-2]); R.append(L.dnoise(d)/np.sqrt(2)); F.append(L.dnoise(X))
    return np.array(R),np.array(F)
RL,FL=go(list(ms.index[(ms>40)&(ms<60)][:200])); ref=np.median(RL,0); rf=np.median(FL,0); print('late median diff-noise',np.percentile(ref,[10,50,90]),'raw',np.percentile(rf,[10,50,90]))
for c,s in (('ded',t.intensity_e10>=600),('par',t.intensity_e10<600)):
  for lo,hi in ((1,1.1),(1.1,1.3),(1.3,1.6),(1.6,2),(2,2.5),(2.5,3),(3,4),(4,5),(6,7),(9,10)):
    R,F=go(list(ms.index[s&(ms>=lo)&(ms<hi)][:80])); q=R/ref; g=F[:,1:-1]/rf[1:-1]
    a=F[:,:-2]; bb=F[:,2:]; both=(a>r.ref.thr[:-2])&(bb>r.ref.thr[2:]); par=both&(np.maximum(a/rf[:-2],bb/rf[2:])<.4)
    print(c,lo,hi,len(R),'both live_cm-working',both.mean().round(3),'diff noise / late',np.percentile(q[both],[10,50,90]).round(2) if both.sum()>20 else '', '| of these raw noise<0.4 late:',(par.sum()/max(both.sum(),1)).round(2),np.percentile(q[par],[10,50,90]).round(2) if par.sum()>20 else '', '| both dead', np.percentile(q[(a<r.ref.thr[:-2])&(bb<r.ref.thr[2:])],[50,90]).round(2))
