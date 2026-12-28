"""rise.py -- mean charge against sample number for late triggers of run_40 (channels above 8 sigma), A and C, both views; same for a run_79 sample if its waveforms are here"""
import sys,glob; sys.path.insert(0,'/tmp/fd_repo'); import numpy as np,pandas as pd
from wft.io import FeuReader
S='runs/run_40/scint_dr800_A545_00_00/'; t=pd.read_parquet('times_40_scint_dr800_A545_00_00.parquet'); w=set(t.event_id[(t.t_ms>5)&(t.tag=='00')].tolist()[:900])
for feu in(3,4,7,8):
    r=FeuReader(glob.glob(S+f'decoded_root/*000_0{feu}.root')[0]); H=np.zeros(r.n_sample); P=np.zeros(r.n_sample); st=np.zeros(r.n_sample); nh=[]; occ=np.zeros(512)
    for e,f,W in r.iter_events(w):
        h=(W.max(1)>8*r.noise)&(W.max(1)>60); occ+=h; nh.append(h.sum())
        if not 4<h.sum()<100: continue
        X=W[h]; H+=X.sum(0)/X.sum(); P+=np.bincount(X.argmax(1),minlength=r.n_sample); on=(X>.25*X.max(1)[:,None]).argmax(1); st+=np.bincount(on,minlength=r.n_sample)
    print('FEU',feu,'noise',np.median(r.noise).round(1),'hits/event median',np.median(nh),'hot >25 %',(occ>.25*len(nh)).sum(),np.where(occ>.25*len(nh))[0][:12]); print('  onset',st.astype(int).tolist()); print('  peak ',P.astype(int).tolist()); print('  mean ',np.round(H/H.max(),2).tolist())
