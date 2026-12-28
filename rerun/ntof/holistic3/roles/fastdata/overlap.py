"""overlap.py -- fit of the 478 keV share against energy: f x (1-exp(-k x)), k = boron column / 2.5 mm natural B4C at 2.52 g/cm3; then overlap of disc and frame against the distance of disc and beam, slow and fast profile -> overlap.csv"""
import io,contextlib,numpy as np,pandas as pd,uproot
with contextlib.redirect_stdout(io.StringIO()):
    import beamden as B
from scipy.optimize import least_squares
R=pd.read_csv('f478.csv'); x=-np.log(1-np.minimum(R.black,1-1e-12)); x=.0055*3840*np.sqrt(.0253/R.E_eV)
for lab,k in (('all',R.t0>0),('0.2-9 ms',(R.t0>=.19)&(R.t0<9)),('0.5-9 ms',(R.t0>=.5)&(R.t0<9)),('0.1-1.2',R.t0<1.2)):
    for col in('share','share_none'):
        g=lambda p:((R[col]-p[0]*(1-np.exp(-p[1]*x)))/(.04*R[col]))[k]; o=least_squares(g,[.4,1.5]); C=np.linalg.inv(o.jac.T@o.jac)**.5 if False else np.sqrt(np.diag(np.linalg.inv(o.jac.T@o.jac))); print(lab,col,'overlap %.3f+-%.3f thickness factor %.2f+-%.2f chi2 %.1f/%d'%(o.x[0],C[0],o.x[1],C[1],2*o.cost,k.sum()-2))
# slow profile
f=uproot.open(B.D+'ear2_profile_july2021_L19.3.root'); b=f['bands'].arrays(library='np'); n,e=__import__('ear2_beam.flux',fromlist=['x']).per_pulse(); c=np.sqrt(np.maximum(e[1:]*e[:-1],1e-30)); H=0
for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
    m=(c>max(lo,2e-3))&(c<min(hi,1.)); w=n[m].sum()
    if w>0: h,X,_=f[f'prof_{i:03d}'].to_numpy(); h=np.clip(h,0,None); H=H+w*h/h.sum()
H=H/H.sum(); X=10*(X[1:]+X[:-1])/2; gx,gz=np.meshgrid(X,X,indexing='ij'); print('slow centroid',(H*gx).sum().round(2),(H*gz).sum().round(2),'rms',((H*(gx-(H*gx).sum())**2).sum()**.5).round(2))
D=B.dens(19.475,(0,0),1.,0.); fx,fz=(D*B.GX).sum()*.16,(D*B.GZ).sum()*.16; print('fast centroid',fx,fz); rows=[]
for ang in(158,90,0):
  for d in range(0,56,4):
    px,pz=d*np.cos(np.radians(ang)),d*np.sin(np.radians(ang))   # disc centre from the PIPE axis
    r=np.hypot(gx-px,gz-pz); rf=np.hypot(B.GX-px,B.GZ-pz); rows.append(dict(ang=ang,d=d,slow=H[r<32].sum(),slow_ring=H[(r>34)&(r<42)].sum(),fast=(D*(rf<32)).sum()*.16,fast_ring=(D*((rf>34)&(rf<42))).sum()*.16))
O=pd.DataFrame(rows); O.to_csv('overlap.csv',index=False); print(O.round(3).to_string())
