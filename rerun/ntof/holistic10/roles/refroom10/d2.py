import numpy as np
from ntof_calorimetry import scint_cal as sc
H='/media/ucla/work/ntof_pass2/'; T=np.array([1.008,3.6,7,20.])
def late(r):   # per bar-sum: constant [/ms/pulse] and 12B [/ms per 7e12 at t=0], 3-7 MeV, 30-79 ms
    z=np.load(H+f'holistic8/soft/x_{r}.npz'); TE,EE=z['TE'],z['EE']; h=z['HP'].sum((0,1)); i,j=np.searchsorted(EE,[3-1e-6,7-1e-6]); y=h[:,i:j].sum(1); n=len(z['B']); Q=z['B'][:,1].sum()/7e12; return TE,y,n,Q
X=[];Y=[]
TE,y,n,Q=late(224570); dt=np.diff(TE); ex=29.14*(np.exp(-TE[:-1]/29.14)-np.exp(-TE[1:]/29.14)); k=slice(11,14)
A=np.c_[n*dt,Q*ex][k]; W=1/np.maximum(y[k],1); C=np.linalg.inv(A.T@(A*W[:,None])); b=C@(A.T@(y[k]*W)); print('224570 late y',y[9:],'n',n,'Q',Q); print('const /ms/pulse %.4f+-%.4f  12B/ms/7e12 %.3f+-%.3f -> 12B in 1.008-20 ms %.1f'%(b[0],C[0,0]**.5,b[1],C[1,1]**.5,b[1]*29.14*(np.exp(-1.008/29.14)-np.exp(-20/29.14))))
for rs,lab,F in(((224345,),'none',.154),((224450,),'B4C',.314),((224457,),'3He',.9)):
    N=np.zeros((8,3)); Q=0; nb=0
    for r in rs:
        z=np.load(H+f'holistic4/hard/p_{r}.npz'); P=z['P']; P=P[P['liq']==0]; bb=z['bunches']; ok=np.isin(P['bunch'],bb[:,0].astype(int)); P=P[ok]; Q+=bb[:,1].sum()/7e12; nb+=len(bb)
        m=np.median(P['tf'][P['tf']>0]); tf=np.where(np.abs(P['tf']-m)<200,P['tf'],m); t=(P['tof']-tf)/1e6
        for a in range(4):
            for d in(1,2):
                s=(P['arm']==a)&(P['det']==d); E=sc.plastic_MeV(P['mV'][s].astype(float),'ABCD'[a]+str(d),run=r)[0]; h=(E>3)&(E<7); N[2*a+d-1]=N[2*a+d-1]+np.histogram(t[s][h],T)[0]
    raw=N.sum(0)/Q; cst=b[0]*np.diff(T)*nb/Q; b12=F*b[1]*29.14*(np.exp(-T[:-1]/29.14)-np.exp(-T[1:]/29.14)); o=raw-cst-b12
    print(lab,'pulses',nb,'Q %.1f'%Q,'raw %.1f const %.1f 12B %.1f -> %.1f'%(raw.sum(),cst.sum(),b12.sum(),o.sum()),'by time',o.round(1),'stat %.2f'%((N.sum()**.5)/Q),'bars',(N.sum(1)/Q).round(0))
