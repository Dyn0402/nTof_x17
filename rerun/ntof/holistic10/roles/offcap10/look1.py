import sys,os; os.chdir('/media/ucla/work/ntof_pass2/holistic4/captrk'); sys.path.insert(0,'.')
import numpy as np,pandas as pd; from rates import live,eff
d=pd.read_parquet('trk.parquet',columns=['tag','event_id','arm','x_local','y_local','tanx','tany','ms','nrun','intensity_e10','trig_this_arm','trig_A','trig_B','trig_C','trig_D','point_like','corner_fake','low_charge','q_total','q_rel','t_arr_ns','wall_group_this_arm','wall_mv_this_arm','plastic_mv_this_arm'])
print(d.describe().T.to_string()); d=d[(d.arm!='D')&~d.point_like&(d.intensity_e10>50)]
for a in 'AC':
    g=d[d.arm==a]; ow=g.trig_this_arm&g.ms.between(40,74); px=g.x_local-239.6*g.tanx; py=g.y_local-239.6*g.tany; print(a,'late median',px[ow].median(),py[ow].median()); g=g.assign(px=px-px[ow].median())
    for lab,m in(('own late',ow),('own 4-6',g.trig_this_arm&g.ms.between(4,6)),('own 8-12',g.trig_this_arm&g.ms.between(8,12)),('other 4-6',~g.trig_this_arm&g.ms.between(4,6)),('other 8-12',~g.trig_this_arm&g.ms.between(8,12)),('other late',~g.trig_this_arm&g.ms.between(40,74))):
        q=g[m]; print(a,lab,len(q),'pt',(q.px.abs()<40).mean().round(3),'t_arr q',np.nanpercentile(q.t_arr_ns,[2,10,50,90,98]).round(0),'nan',q.t_arr_ns.isna().mean().round(3),'wg nan',q.wall_group_this_arm.isna().mean().round(3)); print('    ',np.histogram(q.t_arr_ns.clip(-600,900),np.arange(-600,901,100))[0])
