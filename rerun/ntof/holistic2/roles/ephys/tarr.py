from lib import *
d=tracks(['arm','cls','ms','point_like','corner_fake','trig_this_arm','trig_arm','dca_source_mm','t_arr_ns','q_total','chi2_ex','wall_A','wall_C']); d=d[~d.point_like&~d.corner_fake&d.arm.isin(['A','C'])]; d['own']=b(d.trig_this_arm); d['cap']=d.dca_source_mm<30
e=[-1e4,-450,-300,-150,-120,-60,0,60,120,150,300,450,1e4]
for a in 'AC':
  for own in (True,False):
    for lo,hi in ((1.05,3),(3,5),(5,8),(8,12),(12,20),(40,74)):
      for c in ('ded','par'):
        q=d[(d.arm==a)&(d.own==own)&(d.ms>=lo)&(d.ms<hi)&(d.cls==c)]; h=np.histogram(q.t_arr_ns,e)[0]; print(a,'own' if own else 'other',lo,hi,c,len(q),(100*h/len(q)).round(1),'cap %.3f'%q.cap.mean(),'cap in |t|<120 %.3f, late 150-450 %.3f'%(q.cap[q.t_arr_ns.abs()<120].mean(),q.cap[q.t_arr_ns.between(150,450)].mean()),'q med',int(q.q_total.median()),'nan t %.3f'%q.t_arr_ns.isna().mean())
