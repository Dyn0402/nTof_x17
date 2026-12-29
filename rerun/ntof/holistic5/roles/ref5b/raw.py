"""raw.py -- own data cube from the raw pulse lists of role hard: bar x time x .1 MeV, per 7e12 p (12B not removed); edge position of the 2.2 MeV line per time bin; splits. -> raw.npz"""
import numpy as np
from ntof_calorimetry import scint_cal as sc
Z=np.load('../direct/cube2.npz'); T=Z['T']; E=np.arange(.5,10.01,.1); O={}
for p,r in(('none',224345),('B4C',224450),('3He',224457)):
    z=np.load(f'../../holistic4/hard/p_{r}.npz'); P=z['P']; b=z['bunches']; q=b[:,1].sum()/7e12; P=P[(P['liq']==0)]; t=(P['tof']-P['tf'])/1e6; H=np.zeros((8,9,len(E)-1)); L=np.zeros((8,12,len(E)-1)); TL=np.linspace(20,79,13)
    for i in range(8):
        k=(P['arm']==i//2)&(P['det']==i%2+1); 
        if not k.any(): k=(P['arm']==i//2)&(P['det']==i%2)
        e=sc.plastic_MeV(P['mV'][k].astype(float),'ABCD'[i//2]+str(i%2+1),run=r); e=e[0] if isinstance(e,tuple) else e; H[i]=np.histogram2d(t[k],e,[T,E])[0]/q; L[i]=np.histogram2d(t[k],e,[TL,E])[0]/q
    O[p]=H; O[p+'_L']=L; O[p+'_q']=q; ss=lambda a,b_:H[:,:,int(round((a-.5)*10)):int(round((b_-.5)*10))].sum((0,2)); print(p,'dets',np.unique(P['det']),'t max',t.max().round(1),'q',round(q),'low %.0f hard %.0f'%(ss(1,2.5).sum(),ss(3,7).sum()),'| cube2 (12B removed)',Z['D_'+p][:,:6].sum().round(),Z['D_'+p][:,8:24].sum().round())
    print('   hard/time',ss(3,7).round(1),'low',ss(1,2.5).round(1))
np.savez('raw.npz',T=T,E=E,**O)
