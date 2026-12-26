"""beamweight.py -- weight of a 12B birth point for another beam place inside the SAME capsule: w = P(x-bx', z-bz') / P(x-bx, z-bz), P = the fast beam (13.6-100 MeV bands of make_b12_vertex_lib.py), beam along y.
beam place = offset (dx,dz) from the capsule's reference point (-15.2, -8.1).  python beamweight.py = closure: reweighted points against points generated at that place, and the effective statistics."""
import os,numpy as np,uproot
from scipy.ndimage import map_coordinates
CAP=(-15.2,-8.1); GEN=(10.,4.5); G=os.environ.get('G4SRC','/media/ucla/work/ntof_pass2/holistic2/geant/g4/MX17_Full_Geant')+'/data/'
def _map():
    f=uproot.open(G+'ear2_profile_july2021_L19.3.root'); b=f['bands'].arrays(library='np'); v,e=uproot.open(G+'Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); c=np.sqrt(np.maximum(e[1:]*e[:-1],1e-30)); du=np.log(e[1:]/np.maximum(e[:-1],1e-9)); H=0
    for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
        m=(c>max(lo,1.4e7))&(c<min(hi,1e8)); w=(v*du)[m].sum()
        if w>0: h,x,z=f[f'prof_{i:03d}'].to_numpy(); h=np.clip(h,0,None); H=H+w*h/h.sum()
    return H/H.sum(),10*x,10*z
H,XE,ZE=_map(); DX=XE[1]-XE[0]
def P(x,z): i,j=((np.asarray(x)-XE[0])/DX).astype(int),((np.asarray(z)-ZE[0])/DX).astype(int); ok=(i>=0)&(j>=0)&(i<H.shape[0])&(j<H.shape[1]); return np.where(ok,H[np.clip(i,0,H.shape[0]-1),np.clip(j,0,H.shape[1]-1)],0.)
def weight(x,z,place):
    a=P(x-CAP[0]-place[0],z-CAP[1]-place[1]); b=P(x-CAP[0]-GEN[0],z-CAP[1]-GEN[1]); return np.where(b>0,a/np.where(b>0,b,1),0.)
if __name__=='__main__':
    import pandas as pd,subprocess,sys; print('bin mm',DX,'range',XE[0],XE[-1]); A=pd.read_csv('b12_cfrp_ear2_pose1226.csv')
    for pl in((6.,0.),(12.,6.)):
        n=f'/tmp/geant_t/lib_{pl[0]:.0f}_{pl[1]:.0f}.csv'; subprocess.run([sys.executable,G+'../scripts/make_b12_vertex_lib.py',n,'400000','--pose=-15.2,-35,-8.1,-0.020,0.111',f'--beam-offset={CAP[0]+pl[0]},{CAP[1]+pl[1]}'],stdout=subprocess.DEVNULL,check=True); B=pd.read_csv(n); w=weight(A.x_mm,A.z_mm,pl)
        print(pl,'effective / real number of points %.3f'%(w.sum()**2/(w**2).sum()/len(w)),'largest weight / mean %.1f'%(w.max()/w.mean()))
        for k in('x_mm','y_mm','z_mm'): m=(w*A[k]).sum()/w.sum(); s=(w*(A[k]-m)**2).sum()/w.sum(); print('  ',k,'as generated at (10,4.5) %.2f, reweighted %.2f, rms %.2f | made there %.2f +- %.2f, rms %.2f'%(A[k].mean(),m,s**.5,B[k].mean(),B[k].std()/len(B)**.5,B[k].std()))
        ph=lambda d:np.arctan2(d.z_mm-CAP[1],d.x_mm-CAP[0]); h1=np.histogram(ph(A),12,(-np.pi,np.pi),weights=w)[0]/w.sum(); h2=np.histogram(ph(B),12,(-np.pi,np.pi))[0]/len(B); print('   azimuth, reweighted / made there',(h1/h2).round(3))
