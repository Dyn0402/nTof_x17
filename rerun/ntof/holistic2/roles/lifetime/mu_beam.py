"""mu_beam.py -- stopped muons inside beam windows (t > t0 after the flash): delayed pairs of the reduction (first >= 60, second >= 80 mV, 0.15-25 us), plus beam-off runs >= 224608 -> mu.csv"""
import numpy as np,glob,pandas as pd; from mu_fit import fit
M=[];nb=0
for f in sorted(glob.glob('red/lt_*.npz')):
    z=np.load(f); m=z['M']
    if len(m): M.append(m); nb+=(z['q']>1e11).sum()
M=np.concatenate(M); print('beam bunches',nb,'pairs',len(M)); z=np.load('mu_pairs.npz'); P=z['P']; P=P[P[:,0]<8]
if __name__=='__main__':
    for t0 in(30,45,60):
        for a1,a2 in((60,150),(100,150),(100,200),(150,200),(150,250),(200,300)):
            k=(M['t']>t0)&(M['a1']>=a1)&(M['a2']>=a2); r=fit(M['g'][k],600,24500); print('beam t>%d'%t0,a1,a2,'tau %.3f+-%.3f decays %.0f of %d flat %.1f/us'%r)
    rows=[]
    for a1,a2 in((60,150),(100,150),(100,200),(150,200),(150,250),(200,300)):
        for lo in(400,600,1000,1500):
            for t0 in(40,55):
                k=(M['t']>t0)&(M['a1']>=a1)&(M['a2']>=a2); kb=(P[:,3]>=a1)&(P[:,4]>=a2); x=fit(np.r_[M['g'][k],P[kb,2]],lo,24500); r1=fit(M['g'][k],lo,24500); r2=fit(P[kb,2],lo,45000); w=np.array([1/r1[1]**2,1/r2[1]**2]); tt=(np.array([r1[0],r2[0]])*w).sum()/w.sum(); rows.append(dict(a1=a1,a2=a2,lo_ns=lo,t0=t0,tau_beam=r1[0],e_beam=r1[1],tau_off=r2[0],e_off=r2[1],tau=tt,err=w.sum()**-.5,decays=r1[2]+r2[2]))
    R=pd.DataFrame(rows); R.to_csv('mu.csv',index=False); print(R.round(3).to_string())
