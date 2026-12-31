import uproot,numpy as np
f=uproot.open('/media/ucla/work/ntof_pass2/holistic7/ear2_profile_july2021_L19.65.root'); b=f['bands'].arrays(library='np'); H=0
for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
    if lo>=.005 and hi<=.1: h,x,z=f[f'prof_{i:03d}'].to_numpy(); H=H+h
c=5*(x[1:]+x[:-1]); d=c[1]-c[0]; X,Z=np.meshgrid(c,c,indexing='ij'); H=np.clip(H,0,None)/H.sum(); X=X-(X*H).sum(); Z=Z-(Z*H).sum(); a=np.radians(141.84); n=-(X*np.sin(a)+Z*np.cos(a)); e=X*np.cos(a)-Z*np.sin(a); s=np.linspace(-d/2,d/2,9)
def share(on,oe,R,edge=0): return sum((H*(((n+on+u)**2+(e+oe+v)**2)<R*R)).sum() for u in s for v in s)/81
for R in(9,10,11,12): print('disc R',R,'final (8.5,5.2)/(8.9,5.5): %.4f'%(share(8.5,5.2,R)/share(8.87,5.51,R)),'share',round(share(8.5,5.2,R),3),'centred',round(share(0,0,R),3))
# by hand: air 44 cm and .1 mm Kapton, thermal scattering+absorption
NA=.60221; air=1.2e-3*44; for_=lambda sN,sO:air*(.755*sN/14.007+.232*sO/15.999)*NA
kap=.01*1.42*NA/382.3
for lab,sN,sO,sH,sC in(('20 meV',11.5+1.9*(.0253/.02)**.5,4.2,40,5.0),('10 eV',10.2,3.8,20.4,4.74)): A=for_(sN,sO); K=kap*(22*sC+10*sH+2*sN+5*sO); print(lab,'air %.4f window %.4f sum %.4f'%(A,K,A+K))
