"""fold_own.py -- 12B atoms per 7e12 protons in the capsule wrap, by hand: EAR1 activation (arXiv:1604.05749: 68.5 per bunch, sample 0.114 atoms/b, weight w(E) of its Table 1) -> cross-section scale; EAR2 flux (E dN/dE per 7e12 p, whole beam); ray sum through the posed wrap.
Own code (no import from yield). -> fold_own.csv, width_scan.csv"""
import numpy as np,pandas as pd,uproot
D='/media/dylan/data/x17/ear2_beam/'; v,e=uproot.open('/home/dylan/CLionProjects/MX17_Full_Geant/data/Final_evaluated_flux_Phase4_EAR2.root')['h_flux_ear2'].to_numpy(); c=np.sqrt(e[1:]*np.maximum(e[:-1],1e-9))/1e6; du=np.log(e[1:]/np.maximum(e[:-1],1e-9)); k=(c>13.6)&(c<2e3); c,v,du=c[k],v[k],du[k]
a=[12.9676,-33.9199,32.3332,-15.0657,3.36573,-.291966]; w=lambda E:10**sum(q*np.log10(E)**m for m,q in enumerate(a))       # per MeV per mb
E=np.geomspace(13.6,1e4,20001); L=np.log(E); nC=.114e-3                                   # atoms/mb
print('kappa of a flat dN/dE~1/E test (paper 1.565 /mb):',np.trapezoid(w(E)*E,L)/np.trapezoid(np.ones_like(E),L))
f1=lambda x:w(x)*x/nC/1.08                                                               # EAR1 E dN/dE on the 2 cm sample, multiple scattering ~1.08 divided out
for x in(15,20,30,50,100): print(f'{x} MeV: EAR1 on sample {f1(x):.3g}, EAR2 whole beam {np.interp(x,c,v):.3g} per unit lethargy and 7e12 p')
def trap(pk,wd1,wd2,tail): # simple shapes in mb: threshold 13.6, rise to pk, fall, constant tail fraction
    return lambda x:np.where(x<13.6,0,np.where(x<pk,np.clip((x-13.6)/(pk-13.6),0,1)**wd1,np.maximum(np.exp(-(x-pk)/wd2),tail*(pk/np.maximum(x,pk)))))
S={'peak 20, fall 10 MeV':trap(20,1,10,.05),'peak 22, fall 15':trap(22,1.5,15,.05),'peak 20, fall 30':trap(20,1,30,.05),'peak 25, fall 40':trap(25,1,40,.1),'peak 20, fall 10, tail .3':trap(20,1,10,.3)}
z=np.load('/media/ucla/work/ntof_pass2/holistic2/yield/xs/digi.npz')
for n in('TALYS-1.6','G4-Binary','G4-INCL'): S[n]=(lambda n:lambda x:np.interp(x,z[n+'_E'],z[n+'_s'],left=0,right=0))(n)
R=[]
for n,s in S.items():
    N1=np.trapezoid(w(E)*E*s(E),L); sc=68.5/N1; F2=sc*(v*du*s(c)).sum(); R.append(dict(shape=n,scale=sc,sig_peak=sc*s(E).max(),I_mb=sc*np.trapezoid(s(E),L),fold2_1e7=F2/1e7,E50=np.interp(.5,np.cumsum(v*du*s(c))/(v*du*s(c)).sum(),c)))
R=pd.DataFrame(R); print(R.round(3).to_string()); R.to_csv('fold_own.csv',index=False); FOLD=R[R['shape']=='TALYS-1.6'].fold2_1e7.iloc[0]*1e7
# beam profile, weighted with flux x TALYS, at L = 19.3 and 19.75, linear in L
def prof(L0):
    f=uproot.open(D+f'ear2_profile_july2021_L{L0}.root'); b=f['bands'].arrays(library='np'); H=0
    for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
        m=(c*1e6>max(lo,1.36e7))&(c*1e6<min(hi,2e8)); q=(v*du*S['TALYS-1.6'](c))[m].sum()
        if q>0: h,x,_=f[f'prof_{i:03d}'].to_numpy(); h=np.clip(h,0,None); H=H+q*h/h.sum()
    return H/H.sum(),10*(x[1:]+x[:-1])/2
P={l:prof(l) for l in('19.3','19.75')}; from scipy.ndimage import map_coordinates
for l,(H,x) in P.items():
    X,Z=np.meshgrid(x,x,indexing='ij'); mx,mz=(H*X).sum(),(H*Z).sum(); r=np.hypot(X-mx,Z-mz).ravel(); o=np.argsort(r); cu=np.cumsum(H.ravel()[o]); print('L',l,'centroid',round(mx,2),round(mz,2),'rms',round((H*(X-mx)**2).sum()**.5,2),round((H*(Z-mz)**2).sum()**.5,2),'r50 r90 r99',[round(r[o][np.searchsorted(cu,q)],1) for q in(.5,.9,.99)])
yA=np.array([-35,-34,-33,-31,-29,-27,-25,-23,-21,-20,20,21,23,25,27,29,31,33,35,37,39,40,51.]); rA=np.array([0,3.803,5.287,7.206,8.48,9.375,9.994,10.386,10.6,10.6,10.6,10.6,10.386,9.994,9.375,8.48,7.206,5.747,4.708,4.015,3.621,3.5,3.5])
g=np.arange(-45,45.01,.4); GX,GZ=np.meshgrid(g,g,indexing='ij')
def dens(L0,off,wid,halo,Rh=40.):
    """beam density per mm2 at flight path L0 [m] on the capsule-centred grid; off = place of the pipe axis; wid = scale of the width about the centroid; halo = share spread evenly over a disc of radius Rh"""
    u=np.clip((L0-19.3)/.45,-.2,1.6); o=0
    for l,q in(('19.3',1-u),('19.75',u)):
        H,x=P[l]; X,Z=np.meshgrid(x,x,indexing='ij'); mx,mz=(H*X).sum(),(H*Z).sum(); i=((GX-off[0]-mx)/wid+mx-x[0])/(x[1]-x[0]); j=((GZ-off[1]-mz)/wid+mz-x[0])/(x[1]-x[0]); o=o+q*map_coordinates(H,[i,j],order=1)/(x[1]-x[0])**2/wid**2
    return (1-halo)*np.clip(o,0,None)+halo*((GX-off[0])**2+(GZ-off[1])**2<Rh**2)/np.pi/Rh**2
def column(ax,az,off,wrap=.9,wid=1.,halo=0.,L0=19.475,dy=.5):
    n=(1+ax*ax+az*az)**.5; tot=0; D0=[dens(L0+q,off,wid,halo) for q in(-.05,.05)]
    for y in np.arange(-42,58,dy):
        s=(ax*GX+y+az*GZ)/n; r=np.sqrt(np.maximum(GX**2+y*y+GZ**2-s*s,0)); q=np.interp(s,yA,rA,left=-9,right=-9); m=(r>q)&(r<q+.9*(wrap/.9)*(q>0))&(q>-1); t=np.clip((y+50)/100,0,1); tot+=(((1-t)*D0[0]+t*D0[1])*m).sum()*.16*dy
    return tot   # mm of CFRP averaged over the beam
AT=1.55*.8968/12.011*.60221e-3/10      # atoms/mb per mm
PO={'(6,0)':(-.082,.097,(6,0)),'(8,2)':(-.046,.108,(8,2)),'(10,4.5)':(-.02,.111,(10,4.5)),'(12,6)':(-.01,.13,(12,6)),'(0,0) upright':(0,0,(0,0))}; ATT=.907
W=[]
for n,(ax,az,off) in PO.items():
    for wid in(.8,.9,1.,1.1,1.2,1.4):
        for halo in(0.,.05,.1,.2): p=column(ax,az,off,wid=wid,halo=halo); W.append(dict(pose=n,width=wid,halo=halo,mm=p,N12B=p*AT*FOLD*ATT))
W=pd.DataFrame(W); W.to_csv('width_scan.csv',index=False); print('fold',FOLD); print(W[W.halo==0].pivot(index='pose',columns='width',values='N12B').round(0).to_string()); print(W[W.width==1].pivot(index='pose',columns='halo',values='N12B').round(0).to_string())
ax,az,off=PO['(10,4.5)']; print('L scan at (10,4.5)',{l:round(column(ax,az,off,L0=l)*AT*FOLD*ATT) for l in(19.3,19.43,19.52,19.75,19.95)}, 'wrap',{w_:round(column(ax,az,off,wrap=w_)*AT*FOLD*ATT) for w_ in(.7,.9,1.2,1.5,1.8)})
print('best possible beam place and width:',max((column(ax,az,(q,s),wid=wd)*AT*FOLD*ATT,q,s,wd) for q in(-3,0,3) for s in(-3,0,3) for wd in(.6,.8,1.)))
