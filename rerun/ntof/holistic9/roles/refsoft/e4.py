import numpy as np
from ntof_calorimetry import scint_cal as sc
TB=[1.008,1.6,2.5,4,7,11,20.]
for p,r in(('none',224345),('none',224347),('B4C',224450),('3He',224457)):
    z=np.load(f'/media/ucla/work/ntof_pass2/holistic/early/d/e_{r}.npz'); TE,AE=z['TE'],z['AE']; q=z['bunches'][:,1]; hi=q>5.5e12; Q=np.array([q[~hi].sum(),q[hi].sum()])/7e12; N=np.zeros((2,6))
    for a in 'ABCD':
        for e in range(1,9):
            H=z[f'H_WAL{a}{e}']; k=sc.W.k[f'{a}{(e+1)//2}']/2; lo,h=.5*k,1.2*k
            for c in(0,1):
                C=np.vstack([np.zeros(H.shape[2]),np.cumsum(H[c],0)]); D=np.diff(np.array([np.interp(np.log(TB),np.log(TE),C[:,i]) for i in range(H.shape[2])]).T,axis=0)
                for t in range(6): N[c,t]+=np.diff(np.interp(np.log([lo,h]),np.log(AE),np.r_[0,np.cumsum(D[t])]))[0]
    R=(N[1]/Q[1])/(N[0]/Q[0]); T=(N[1].sum()/Q[1])/(N[0].sum()/Q[0]); print(p,r,'wall ends ~.5-1.2 MeV ded/par total %.3f'%T,'by time',R.round(3),'counts/7e12 %.0f'%(N.sum()/Q.sum()/2))
