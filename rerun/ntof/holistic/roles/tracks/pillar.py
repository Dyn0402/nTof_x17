"""pillar.py -- 1D and 2D search for a periodic modulation (pillars: triangular 4.49 mm) in the rate and the charge of late tracks at the mesh.  Power at each wave vector against the neighbouring wave vectors."""
import numpy as np,pandas as pd
for a in 'ACD':
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['x_local','y_local','q_total','tanx','tany','chi2dof_x'],filters=[('gated','==',True),('ms','>=',15),('cosmic','==',False)]); d=d[(d.x_local.abs()<130)&(d.y_local.abs()<110)]
    x,y=d.x_local.to_numpy(float),d.y_local.to_numpy(float); lq=np.log(d.q_total.to_numpy(float).clip(100,1e5)); lq=np.clip(lq-np.median(lq),-1.2,1.2); X,Y=130,110; tap=np.cos(np.pi*x/2/X)**2*np.cos(np.pi*y/2/Y)**2
    print(a,'n',len(d)); 
    for th0,kk in (('reciprocal 1/3.888 mm',1/3.888),('strip 1/0.78',1/.78),('1/4.68',1/4.68),('1/31.2',1/31.2)):
        best=[]
        for th in np.arange(0,180,3.):
            for dk in (-.012,-.006,0,.006,.012):
                k=(kk+dk); kx,ky=k*np.cos(np.radians(th)),k*np.sin(np.radians(th)); ph=np.exp(2j*np.pi*(kx*x+ky*y)); s=(tap*ph).sum()/tap.sum(); c=(tap*(lq-np.average(lq,weights=tap))*ph).sum()/tap.sum(); best.append((abs(s)*2,abs(c)*2,th,round(1/k,3)))
        B=np.array(best); n0=2*np.sqrt((tap**2).sum())/tap.sum(); i=B[:,0].argmax(); j=B[:,1].argmax(); print(f'  {th0}: rate amp max {B[i,0]*100:.2f} % at angle {B[i,2]:.0f}, period {B[i,3]} (median {np.median(B[:,0])*100:.2f} %, shot noise {n0*88.6:.2f} %); charge amp max {B[j,1]*100:.2f} % at {B[j,2]:.0f}, {B[j,3]} (median {np.median(B[:,1])*100:.2f})')
