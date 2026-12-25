from lib import *
for r in(224622,224706):
    P,dt,bl,q=prep(r,on=False); T=trig(P,dt=dt); n=np.histogram(T['b'],np.r_[bl,bl[-1]+1])[0]; print(r,'bunches with >12 triggers',(n>12).sum(),'rest rate Hz',n[n<=12].sum()/(n<=12).sum()/.08,'max',np.sort(n)[-8:])
    b=bl[np.argsort(n)[-4:]]; 
    for x in b: print(x,np.histogram(T['t'][T['b']==x],np.arange(0,81,5))[0])
    z=load(r); k=np.isin(z['ix_BunchNumber'],b); print({c:z['ix_'+c][k] for c in('PSpulse','PulseIntensity','Time','user')})
