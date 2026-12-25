import sys; from lib import *
B=np.array([50,60,75,95,118,150,190,240,300,380,480,600,760,960,1200,1500.])
for r in map(int,sys.argv[3:]):
    z=load(r); P=z['P']; pi=dict(zip(z['ix_BunchNumber'],z['ix_PulseIntensity'])); I=np.array([pi.get(b,0) for b in z['bunches']]); Q=I.sum()/7e12
    t=P['t_us']/1e3; m=(t>float(sys.argv[1]))&(t<float(sys.argv[2])); L=P[m]
    for a in range(4):
        q=L[(L['arm']==a)]; c=peak(q['dt'][(q['w']>25)&(q['p']>100)]); 
        for lab,var,cut in(('p',"p",q['w']>=25),('w','w',q['p']>=100)):
            x=q[cut&(np.abs(q['dt']-c)<40)][var]; y=q[cut&(np.abs(q['dt']-c-150)<40)][var]; b=B if var=='p' else np.array([15,20,25,30,36,44,55,68,85,105,130,160,200,250,320,400.])
            h=(np.histogram(x,b)[0]-np.histogram(y,b)[0])/Q; print(r,ARM[a],lab,round(c,1),np.round(h,2),round(h.sum(),1))
