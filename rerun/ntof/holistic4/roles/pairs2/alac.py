"""alac.py -- two electrons of one 27Al capture cascade in A and C, captrk's 3.6e7 captures (A,C only) -> alac.csv: tracked own triggers per capture, pairs in the signal and side region per tracked own trigger, by angle"""
from simlib import *; D='/media/ucla/work/ntof_pass2/holistic4/captrk/sim2/'; b=sorted(f[:-6] for f in glob.glob(D+'al_*_n.txt')); d,N=read(b,seed=8); print('captures %.2e files %d'%(N,len(b)))
den={a:(d.tr&d.trk&(d.arm==i)).sum()/N for a,i in (('A',2),('C',3))}; print('tracked own triggers per 1e5 captures',{k:round(1e5*v,2) for k,v in den.items()})
j=twoarm(d); print('ordered pairs with trigger, tracks, wall',len(j)); O=[]
for x,i in (('A',2),('C',3)):
    z=j[j.arm1==i].reset_index(drop=True)
    if len(z)==0: continue
    m=smear(z,'cos',0.,rep=50); w=m.w*z.h.to_numpy()[m.k]
    for r in ('sig','sb'):
        for lo,hi in ((100,110),(110,150),(150,180),(100,180)): O.append(dict(trigger=x,reg=r,lo=lo,hi=hi,events=len(z),per_tracked_trigger=w[m[r]&(m.open>lo)&(m.open<=hi)].sum()/N/den[x]))
O=pd.DataFrame(O); O.to_csv('alac.csv',index=False); print(O.to_string())
