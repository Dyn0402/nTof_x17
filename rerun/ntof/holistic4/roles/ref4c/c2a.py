"""c2a.py -- the early runs stop at 20 ms, so late 12B cannot check them. In-run handle: pulses above 8.5 MeV at 1-19.9 ms against the 12B expected from the late production data (F, exp). Also production itself as control."""
from lib4c import *; np.set_printoptions(linewidth=220,precision=2,suppress=True)
E=np.array([3,4,5,6,7,8,9,10,11,12,14.]); ex=lambda a,b,t=29.14:np.exp(-a/t)-np.exp(-b/t); T0,T1=1.0079,19.9; k=ex(T0,T1)/ex(32,79); kc=(T1-T0)/47
print('scale late->early: 12B %.3f, constant %.3f'%(k,kc))
if __name__=='__main__':
    for per in('none','B4C','3He','prod'):
        d=0;v=0;s=0;vs=0; rr=[]
        for b in BARS:
            n,Q=cnt(per,b,E,T0,T1); p,QP=cnt('prod',b,E,32,79); d=d+n/Q; v=v+n/Q**2; s=s+F[per]*k*p/QP; vs=vs+(F[per]*k)**2*p/QP**2; m=E[:-1]>=9; rr.append(((n/Q)[m].sum(),(F[per]*k*p/QP)[m].sum(),np.sqrt((n/Q**2)[m].sum())))
        print(per,'E',E[:-1]); print('  all  ',d); print('  stat ',np.sqrt(v)); print('  12Bpr',s); print('  net  ',d-s); print('  >9 MeV per bar data',np.array([x[0] for x in rr]),'\n        12B pred      ',np.array([x[1] for x in rr]),'\n        err           ',np.array([x[2] for x in rr]))
