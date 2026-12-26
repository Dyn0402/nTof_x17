"""dencheck.py -- denominators() against trigger's livetime.csv, and what the triggers without a hit change (run with the patched repo on PYTHONPATH) -> denominators.csv"""
import os,sys; os.environ['X17_TRIGGERS']='/media/ucla/work/ntof_pass2/holistic2/tables/triggers'
import pandas as pd,numpy as np; from sept26_prelim_analysis import pass1_tracks as P
L=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/holistic/tables/livetime.csv'); pd.set_option('display.width',220)
for c in ('ded','par'):
    l=L[L.cls==c]; E=np.r_[l.lo,l.hi.iloc[-1]]; d=P.denominators(E,intensity_class=c); r=(d.n_true/d.protons*1e12/(d.hi_ms-d.lo_ms)).to_numpy()/l.true_per_1e12p_ms.to_numpy(); print(c,'pulses',d.pulses[0],l.nb.iloc[0],'ratio to livetime.csv: min %.4f max %.4f median %.4f; recorded/their k_all %.5f'%(r.min(),r.max(),np.median(r),d.n_recorded.sum()/l.k_all.sum())); print(np.round(r,3).tolist())
O=[]
for a in (None,'A','C','D'): d=P.denominators([8,12,16,20,26,35,50,74],arm=a); d.insert(0,'arm',a or 'all'); O.append(d)
O=pd.concat(O); O['no_hit_percent']=100*(1-O.n_with_hit/O.n_recorded); print(O.round(4).to_string()); O.to_csv('denominators.csv',index=False)
