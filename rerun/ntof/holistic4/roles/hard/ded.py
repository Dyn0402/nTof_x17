"""ded.py -- hard and soft plastic pulses per proton, dedicated against parasitic bunches (early's histograms, class > 5.5e12), ref3's gains, 1-20 ms"""
from lib import *
for per,rs in dict(none=[224345,224347,224349,224353],B4C=[224450,224451,224452,224453,224454],**{'3He':[224456,224457,224462,224464,224467]}).items():
    N=np.zeros((2,3,2)); Q=np.zeros(2)
    for r in rs:
        fn=f'/media/ucla/work/ntof_pass2/holistic/early/d/e_{r}.npz'; 
        if not os.path.exists(fn): continue
        z=np.load(fn); TE,AE=z['TE'],z['AE']; q=z['bunches'][:,1]; hi=q>5.5e12; Q+=[q[~hi].sum()/7e12,q[hi].sum()/7e12]
        for b in BARS:
            H=z[f'H_PSS{b}']
            for c in(0,1):
                for t,(a,e) in enumerate(((1.,4.),(4.,8.),(8.,20.))):
                    u,v=np.searchsorted(TE,[a,e]); y=np.r_[0,np.cumsum(H[c,u:v].sum(0))]
                    for w,(lo,h) in enumerate(((1,1.75),(3,7))): m=mv(np.array([lo,h]),GN[per,b]*P.k[b],P.c[b]*GN[per,b]); N[c,t,w]+=np.diff(np.interp(np.log(m),np.log(AE),y))[0]
    r=(N[1]/Q[1])/(N[0]/Q[0]); e=r*np.sqrt(1/N[0]+1/N[1]); print(per,'Q',Q.round(),'dedicated/parasitic per proton, rows time 1-4,4-8,8-20, cols soft hard\n',r.round(3).tolist(),'+-',e.round(3).tolist())
