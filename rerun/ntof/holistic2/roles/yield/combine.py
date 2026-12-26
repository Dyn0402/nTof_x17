"""combine.py -- beam offset (dx,dz) from the tracks (chi2 surfaces of posescan and jointpose, smoothed by a quadratic because single fits scatter by ~5), from the arm rates (outside subtracted, even runs; 5 % per arm) and together. -> combine.csv"""
import numpy as np,pandas as pd
c=pd.read_csv('poses.csv'); c['E']=c.E.astype(str); A=c[(c.cfg=='q6')&(c.E=='3.3')&(c.sel=='even')].set_index('arm').N; J=pd.read_csv('jointpose.csv'); K=pd.concat([J,pd.read_csv('jointpose_plain.csv'),pd.read_csv('posescan.csv')]); K=K[(K.chi2<45)]
def q(x,z): return np.stack([np.ones_like(x),x,z,x*x,z*z,x*z],-1)
def surf(k,v): p=np.linalg.lstsq(q(k.beam_dx.to_numpy(float),k.beam_dz.to_numpy(float)),v,rcond=None)[0]; return p,np.std(v-q(k.beam_dx.to_numpy(float),k.beam_dz.to_numpy(float))@p)
pt,st=surf(K,K.chi2); q0=pd.read_csv('arms2_right_tables.csv'); q0=q0[(q0.bar=='arm')&(q0.sel=='even')&(q0.E.astype(str)=='3.3')].set_index('arm').N
G=np.stack(np.meshgrid(np.arange(3,15.01,.25),np.arange(-3,9.01,.25),indexing='ij'),-1).reshape(-1,2); T=q(G[:,0],G[:,1])@pt; L={a:q(G[:,0],G[:,1])@surf(J,np.log(J['N_'+a]/q0[a]))[0] for a in 'ABCD'}
def arms(mass): N=np.stack([A[a]*np.exp(L[a]) for a in 'ABCD'],1); m=N.mean(1); return (((N/m[:,None]-1)/.05)**2).sum(1),N,m
xa,N,m=arms(1); print('scatter of the track chi2 about the quadratic',round(st,1))
for nm,x in(('tracks',T),('arms',xa),('both',T+xa),('both, track errors x1.4 (scatter)',T/2+xa)):
    w=np.exp(-.5*(x-x.min())); w/=w.sum(); mu=w@G; sd=np.sqrt(w@(G-mu)**2); i=x.argmin(); print(f'{nm:36s} min {x.min():5.1f} at {G[i]}  mean {mu.round(1)} +- {sd.round(1)}  tracks {T[i]:.1f} arms {xa[i]:.1f}  N {N[i].round(0)} mean {m[i]:.0f}')
