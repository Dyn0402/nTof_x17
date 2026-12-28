"""rise2.py -- as rise.py, hot channels masked (> 4 % of the events), only clusters of >= 3 neighbouring strips; onset of the cluster sum. -> hot.json"""
import glob,sys,json; sys.path.insert(0,'/tmp/fd_repo'); import numpy as np,pandas as pd
from wft.io import FeuReader
from wft import io as wio
from ntof_tracking import wft_beam as wb
S='runs/run_40/scint_dr800_A545_00_00/'; t=pd.read_parquet('times_40_scint_dr800_A545_00_00.parquet'); w=set(t.event_id[(t.t_ms>5)&(t.tag=='00')].tolist())
HOT={}
for arm,fs in(('A',(3,4)),('C',(7,8))):
    cfg=wb.BeamConfig(KEY='x',RUN='run_40',SUB_RUN='scint_dr800_A545_00_00',DET_NAME='mx17_'+arm,MX17_FEU_X=fs[0],MX17_FEU_Y=fs[1],BASE_PATH='runs/',OUT_BASE='/tmp',HITS_DIR='combined_hits_root',conditions={}); pm=wio.strip_position_map(cfg)
    for feu in fs:
        r=FeuReader(glob.glob(S+f'decoded_root/*000_0{feu}.root')[0]); ev=[(e,W) for e,f,W in r.iter_events(w)]; A=np.stack([(W.max(1)>8*r.noise)&(W.max(1)>50) for _,W in ev]); occ=A.mean(0); hot=occ>max(.04,4*np.median(occ)); HOT[feu]=np.where(hot)[0].tolist(); pos=pm[feu]; ns=r.n_sample; on=np.zeros(ns); H=np.zeros(ns); n=0; end=np.zeros(ns); npos=[]
        for (e,W),h in zip(ev,A):
            h=h&~hot&np.isfinite(pos)
            if not 3<=h.sum()<60: continue
            c=np.where(h)[0]; c=c[np.argsort(pos[c])]; g=np.split(c,np.where(np.diff(pos[c])>2.5)[0]+1); g=max(g,key=lambda q:W[q].max(1).sum())
            if len(g)<3: continue
            X=W[g].sum(0); X=X/X.max(); H+=X; k=np.where(X>.25)[0]; on[k[0]]+=1; end[k[-1]]+=1; n+=1; npos.append(pos[g].mean())
        print(arm,'FEU',feu,'hot',hot.sum(),'median occ %.4f'%np.median(occ),'clusters',n,'of',len(ev)); print('  onset',on.astype(int).tolist()); print('  end  ',end.astype(int).tolist()); print('  mean ',np.round(H/max(H.max(),1e-9),2).tolist()); print('  place',np.histogram(npos,np.arange(0,401,40))[0].tolist())
json.dump(HOT,open('hot.json','w'))
