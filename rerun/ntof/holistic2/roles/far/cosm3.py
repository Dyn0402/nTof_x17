import numpy as np,pandas as pd
L=pd.read_csv('live.csv'); e=np.r_[L.lo,74.]; T=L.live_s.to_numpy(); m=(e[1:]+e[:-1])/2
B={'A':(.6804,.1078,.4693),'C':(.5905,.0931,.4055),'D':(.3228,.0586,.2120)}
for a in 'ACD':
    d=pd.read_parquet(f'cache/base_{a}.parquet',columns=['ms','s','own']); f=np.histogram(d.ms[d.s.abs()>60],e)[0]; p=np.histogram(d.ms[d.s.abs()<30],e)[0]
    for lo in (24,32,45):
        u=m>lo
        # far = r*(point - cosmics) + k*cos + (fast part b*exp(-t/6))
        P=(p/T-B[a][1]); y=f/T; er=np.sqrt(f)/T
        for nm,cols in (('ratio+cos',[P,np.ones(11)]),('ratio+fast+cos',[P,np.exp(-(m-25)/6),np.ones(11)])):
            X=np.c_[tuple(cols)]; A=(X/er[:,None])[u]
            if A.shape[0]-A.shape[1]<2: continue
            cv=np.linalg.inv(A.T@A); q=cv@A.T@(y/er)[u]; print(a,'t>%d'%lo,nm,'far/point %.4f+-%.4f'%(q[0],cv[0,0]**.5),'const %.3f+-%.3f Hz (beam-off %.3f)'%(q[-1],cv[-1,-1]**.5,B[a][2]),'fast %.2f'%q[1] if len(q)>2 else '','chi2 %.1f/%d'%((((y-X@q)/er)[u]**2).sum(),u.sum()-len(q)))
