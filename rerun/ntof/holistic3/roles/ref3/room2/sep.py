"""pile-up: rates and pulse separations in one bar"""
import numpy as np; np.set_printoptions(linewidth=220,suppress=True,precision=3)
for r in(224345,224450,224457,224570):
    z=np.load(f'r_{r}.npz'); TE,AE=z['TE'],z['AE']; print(r)
    for b in('A1','B1','C1','D2'):
        H=z['H_'+b]; Q=z['Q_'+b[0]]; R=[H[np.searchsorted(TE,u):np.searchsorted(TE,v)].sum()/Q/(v-u)/1e3 for u,v in((1,1.5),(1.5,3),(3,8),(8,20))]; D=z['D_'+b]; n=D.sum(1)
        # fraction of pulses missing from the gaps: extrapolate density of separations 300-600 ns to 0
        f=[1-(D[w,:30].sum())/(D[w,30:60].mean()*30*np.exp(0)) if D[w,30:60].mean() else 0 for w in range(4)]
        print(b,'rate [1/us] 1-1.5,1.5-3,3-8,8-20 ms',np.array(R),'missing in 0-300 ns',np.array(f),'first bins (1-3 ms)',D[0,:12]/max(D[0,30:60].mean(),1),'amp/area',z['S_'+b]/z['S_'+b][3])
