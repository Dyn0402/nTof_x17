"""what the clean-up of the stage 1 file removed from the sample used (holistic6/neigh): second electrons by energy, raw against cleaned"""
import pandas as pd,numpy as np
c='ev kind x y z ux uy uz ke'.split(); J='/home/dylan/.claude/jobs/22d6414e/tmp/neigh/run/'; G='/media/ucla/work/ntof_pass2/holistic6/neigh/gen/'
A=[];B=[];nb=[0]*5
for i in (1,2,3):
    r=pd.read_csv(J+f's1_{i}.ph',sep=' ',names=c); f=pd.read_csv(G+f'p1_{i}.ph',sep=' ',names=c)
    for d,o in ((r,A),(f,B)):
        e=d[d.kind>0].sort_values(['ev','ke'],ascending=[True,False]); e['r']=e.groupby('ev').cumcount(); s=e[(e.r>0)&(e.uy.abs()<.8*np.hypot(e.ux,e.uz))]; o.append(np.histogram(s.ke,[.3,.5,.7,1,1.5,2.5,20])[0])
a,b=sum(A),sum(B); print('raw',a,'cleaned',b,'ratio',(b/a).round(3),'all %.3f'%(b.sum()/a.sum()))
