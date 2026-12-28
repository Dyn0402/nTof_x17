"""Known corners of the four aluminium gas frames (440 mm bars, 30 mm wide, window side at |z|=209.6 / |x|=209.1), clicked in four photos; pose per photo, then capsule."""
import numpy as np,json,sys
from scipy.optimize import least_squares
from ba5 import *
KN={'Al':(-236.35,220,209.6),'Ar':(203.65,220,209.6),'AlO':(-236.35,220,239.6),'Dt':(209.1,220,-204.5),'Db':(209.1,220,235.5),'Cr':(237.3,220,-209.6),'BtI':(-209.1,220,-235.75),'BbI':(-209.1,220,204.25),'BtO':(-239.1,220,-235.75),'BbO':(-239.1,220,204.25)}
CL={3:{'Al':(-229.4,220.6),'Ar':(218.5,208.8),'AlO':(-229,250.6),'Dt':(225,-225.3),'Db':(225.3,233.1),'Cr':(256.3,-234),'BtI':(-211.5,-243.1),'BbI':(-200.6,215.2),'BtO':(-243.1,-243.1),'BbO':(-230,215)},
 0:{'Ar':(218.8,206.3),'Dt':(217.1,-239.4),'Cr':(248.75,-247.5)},1:{'Ar':(211.3,200.6),'Dt':(216.9,-232.5),'Cr':(247.75,-239.9),'BtI':(-223.4,-251.9),'BtO':(-254.6,-250.6)},
 2:{'Cr':(244.1,-235),'BtI':(-221.9,-243.1),'BtO':(-254,-242.8)}}
if __name__=='__main__':
    import scale; b=np.load('ba_tight.npz'); scale.c,scale.f,scale.k=b['c'],b['f'],b['k']
    px={i:{n:(scale.back(i,220,p)+(np.array([-4,-12]) if (i,n)==(0,'Ar') else 0)).round(1).tolist() for n,p in d.items()} for i,d in CL.items()}
    json.dump(px,open('frame_px.json','w'),indent=0)
    n=list(px[3]); A=np.array([KN[q] for q in n],float); B=np.array([px[3][q] for q in n]); c0=b['c'][3]
    for f in (2730,2784,2840):
        for kk in (0,-.03):
            for fr in ((0,0),(1,1)):
                fun=lambda x:np.r_[(proj(np.repeat(x[None,:6],len(A),0),x[6:8]*fr,f,[kk,0],A)[0]-B).ravel()/2, x[6:8]/25]
                s=least_squares(fun,np.r_[c0,0,0],x_scale=np.r_[[.01]*3,[5]*3,10,10],loss='soft_l1'); r=(proj(np.repeat(s.x[None,:6],len(A),0),s.x[6:8]*fr,f,[kk,0],A)[0]-B)
                print(f,kk,fr[0],'rms',np.sqrt((r**2).mean()).round(2),'cam',s.x[3:6].round(1),'pp',s.x[6:8].round(0))
    print(dict(zip(n,r.round(1).tolist())))
