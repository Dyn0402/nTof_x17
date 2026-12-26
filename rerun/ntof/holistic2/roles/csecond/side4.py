"""side4.py -- true second-electron fraction for a PIPE-AXIS offset (dx,dz). yield's beamoff.dens() takes the CENTROID of the fast beam, which sits at (-3.55,+0.30) mm from the pipe axis (ref_yield), so the library is re-weighted with dens(dx-3.55, dz+0.30).
Side profile of the fraction = average of the three samples (side3.csv); shares per side from the re-weighted library, corrected by b12test's direct shares at (10,4.5). -> side4.csv"""
import sys,os; sys.path[:0]=['/media/ucla/work/ntof_pass2/holistic2/yield']; os.chdir('/media/ucla/work/ntof_pass2/holistic2/yield'); from beamoff import *
O='/media/ucla/work/ntof_pass2/holistic2/csecond/'; K=pd.read_parquet(O+'cache_side.parquet'); c=(K.phi//15).astype(int).to_numpy()*7+np.clip(((K.s+35)//12).astype(int).to_numpy(),0,6); X=pd.read_csv(O+'side3.csv'); B_=[-1,-.7,-.3,.3,.7,1.001]; R=[]
def shares(dx,dz):
    q=dens(dx-3.55,dz+.30); h=np.bincount(cell,q,168)/q.sum(); w=np.where(g>1e-5,h/np.maximum(g,1e-9),0)[c]; out={}
    for a in 'AC': m=(K.ch==a).to_numpy(); v=w[m]; p=K.pair.to_numpy()[m]; n=np.bincount(np.digitize(K.toward[m],B_)-1,v,5); out[a]=(n/n.sum(),100*(v*p).sum()/v.sum(),100*np.sqrt((v**2*p).sum())/v.sum())
    return out
PR={}
for a in 'AC': z=X[X.arm==a]; p=z[[f'p{i}' for i in range(5)]].to_numpy(); e=z[[f'e{i}' for i in range(5)]].to_numpy(); w=e**-2; PR[a]=((p*w).sum(0)/w.sum(0),w.sum(0)**-.5,z[z['sample']=='b12test (10,4.5)'][[f'share{i}' for i in range(5)]].to_numpy()[0])
s0=shares(10,4.5)
for a in 'AC': print(a,'shares at (10,4.5): re-weighted',s0[a][0].round(3),'direct',PR[a][2].round(3),'| fraction of the re-weighted library alone %.3f ± %.3f'%s0[a][1:])
for dx,dz in ((6,0),(10,4.5),(10.9,7.0),(12.6,7.0),(9.2,7.0),(10.9,8.5),(10.9,5.5),(9.3,6.7)):
    s=shares(dx,dz)
    for a in 'AC': m,e,d=PR[a]; h=d*s[a][0]/s0[a][0]; h/=h.sum(); R.append(dict(dx=dx,dz=dz,arm=a,true=(h*m).sum(),err=np.sqrt((h**2*e**2).sum()),lib_only=s[a][1],lib_err=s[a][2]))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv(O+'side4.csv',index=False)
