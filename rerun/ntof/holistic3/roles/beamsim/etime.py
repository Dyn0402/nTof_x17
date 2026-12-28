"""etime.py -- energy-time relation of the target-moderator from the FLUKA dump (particles inside the 5 deg cone, optical-weight ignored): delay = t(dump at y=37 cm) - 0; and equivalent length lambda = v*t. Also the time profile at L = 19.5 m by energy decade, and photon arrival. -> etime.csv"""
import sys,glob; sys.path[:0]=['/home/dylan/PycharmProjects/nTof_x17']; import numpy as np,pandas as pd; from ear2_beam import optical_transport as O
fs=sorted(glob.glob('/media/ucla/work/nTof_x17/gamma_flash/fluka/ph4/*EAR2.bin'))[:200]; d=np.concatenate([np.fromfile(f,O.DT) for f in fs]); wq=lambda x,w,q:np.interp(q,np.cumsum(w[np.argsort(x)])/w.sum(),np.sort(x))
n=d[d['ij']==8]; E=n['E'].astype(float)*1e9; t=n['t'].astype(float)*1e9; be=np.sqrt(1-1/(1+E/939.565e6)**2); L=1950-n['y'].astype(float); T=t+L/be/29.9792458-65.; rows=[]
for lo,hi in [(10**a,10**(a+1)) for a in np.arange(-3,9.)]+[(.014,.124),(1.36e7,1e8)]:
    m=(E>=lo)&(E<hi); w=n['w'][m].astype(float); q=wq(t[m],w,[.05,.5,.95]); g=wq(T[m],w,[.05,.5,.95]); lam=wq(t[m]*be[m]*29.979,w,[.05,.5,.95]); rows.append(dict(E_lo_eV=lo,E_hi_eV=hi,delay05_ns=q[0],delay50_ns=q[1],delay95_ns=q[2],lam05_cm=lam[0],lam50_cm=lam[1],lam95_cm=lam[2],tflash05_ns=g[0],tflash50_ns=g[1],tflash95_ns=g[2]))
R=pd.DataFrame(rows); R.to_csv('etime.csv',index=False); print(R.map(lambda v:f'{v:.3g}').to_string())
g=d[d['ij']==7]; t=g['t']*1e9; w=g['w']; print('photons per proton in cone',w.sum()/len(fs)/1e5); 
for lo,hi in((0,10),(10,100),(100,1e3),(1e3,1e4),(1e4,1e5),(1e5,1e6),(1e6,1e7),(1e7,1e8)):
    m=(t>=lo)&(t<hi); print(lo,hi,'share %.4f mean E %.2f MeV, share above 3 MeV %.2f n %d'%(w[m].sum()/w.sum(),np.average(g['E'][m]*1e3,weights=w[m]) if m.any() else 0,w[m&(g['E']>.003)].sum()/max(w[m].sum(),1e-9),m.sum()))
