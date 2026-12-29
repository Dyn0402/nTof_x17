"""chkbug.py -- how many of the old row-number pairs came from one event; separations old and new"""
from simcap import *
for lab,pat in (('capsule','sim/al_*_arms.parquet'),('frames','sim/off_*_arms.parquet'),('12B',W2+'holistic3/xs/nosheet/sim/pubd_1_arms.parquet')):
    N,T,e=load(pat)
    for a,i in (('A',2),('C',3)):
        x=e[e.arm==i]; p=x[x.groupby(['job','seed','event']).event.transform('size')>=2].sort_values('own_p',ascending=False); gg=p.groupby(['job','seed','event']); q1=gg.nth(0).reset_index(drop=True); q2=gg.nth(1).reset_index(drop=True); same=(q1[EK]==q2[EK]).all(axis=1).mean(); so=np.maximum(abs(q1.um-q2.um),abs(q1.vm-q2.vm)); q=two(p); print(lab,a,'pairs',len(q),'old: same event %.1f %%, median s %.0f mm | new: same event %.0f %%, median s %.0f mm, s<24 mm %.2f'%(100*same,so.median(),100.,q.s.median(),(q.s<24).mean()))
