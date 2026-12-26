"""thr.py -- false 'blocked' flags in quiet late events: noise distribution of the channels, now (0.2 x working value) and with a cap in ADC"""
import numpy as np,live_cm
for run in ('run_145_stat090_0000','run_104_stat090_0003'):
  for feu,p in ((1,'x'),(2,'y')):
    z=np.load(f'/media/ucla/work/ntof_pass1/ana/ringing/cache/{run}_000_feu{feu}.npz'); A=z['A'].astype(np.float32); ms=z['ms']; R=live_cm.Ref(A[:1500]); w=live_cm.dnoise(A)[:,~R.never]; t=R.thr[~R.never]; late=ms>35; early=(ms>3)&(ms<12)
    b=(w<t); print(run,p,'thr med %.1f max %.1f'%(np.median(t),t.max()),'| late: channels flagged %.4f, events with >=5 flagged %.4f, >=30 %.4f'%(b[late].mean(),(b[late].sum(1)>=5).mean(),(b[late].sum(1)>=30).mean()))
    print('   late noise percentiles 0.01/0.1/1/50 %:',np.percentile(w[late],[.01,.1,1,50]).round(1),'| early flagged channels, percentiles 50/90/99/99.9:',np.percentile(w[early][b[early]],[50,90,99,99.9]).round(1))
    for cap in (5,6,7,8): 
        q=w<np.minimum(t,cap); print('   cap',cap,'late events >=5 flagged %.4f'%((q[late].sum(1)>=5).mean()),'early: flagged now but not with cap %.4f'%((b&~q)[early].sum()/b[early].sum()),'20-26 ms %.4f'%((b&~q)[(ms>20)&(ms<26)].sum()/b[(ms>20)&(ms<26)].sum()))
