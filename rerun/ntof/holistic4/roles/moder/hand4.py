"""hand4.py -- T4: neutrons scattered at the target by hand, straight beam, EAR2 profile (19.3 m table), beam neutrons 5 meV - 2 eV, probability of the FIRST scatter in each part per beam neutron.
free or bound cross sections as limits: H 20.5 (free) - 82 b (bound), C 4.74 - 5.55, O 3.76 - 4.23, Al 1.41 - 1.50, 3He 3.1 - 6.0, B 4.3 - 5.2, N 10 - 11.5. The energy dependence of bound H in the epoxy (S(a,b) of polyethylene) lies between."""
import uproot,sys,re,numpy as np,os; os.chdir('../../holistic3/ref3/room2'); exec(open('sim.py').read().split("R='../../room/'")[0].split('"""',2)[2])
sr=open('/home/dylan/CLionProjects/MX17_Full_Geant_room/src/DetectorConstruction.cc').read(); arr=lambda nm:np.array([float(x) for x in re.findall(r'(-?[\d.]+)\*mm',re.search(nm+r'\[n(?:Gas|Al)\] = \{(.*?)\};',sr,re.S).group(1))]); os.chdir('../../../holistic4/moder')
zg,rg,zv,ra,rc=[arr(k) for k in('zGas','roGas','zVessel','roAl','roCFRP')]; rw=np.where(rc>0,ra+2.0,0); print('vessel y',zv,'gas r',rg,'Al r',ra,'CFRP r',rc)
E=np.geomspace(.005,2,250); Em=np.sqrt(E[1:]*E[:-1]); wE=np.diff([N(E[0]*.999999,x) for x in E]); wE/=wE.sum(); sv=np.sqrt(.0253/Em); rng=np.random.default_rng(1)
f_=uproot.open('/home/dylan/CLionProjects/MX17_Full_Geant_room/data/ear2_profile_july2021_L19.3.root'); h_=f_[f_.keys()[0]]; v_,xe,ye=h_.to_numpy(); v_=np.clip(v_,0,None); i_=rng.choice(v_.size,4000,p=v_.ravel()/v_.sum()); a_,b_=np.unravel_index(i_,v_.shape); u_=10. if abs(xe[-1])<12 else 1.; x=(xe[a_]+rng.random(4000)*np.diff(xe)[a_])*u_; z=(ye[b_]+rng.random(4000)*np.diff(ye)[b_])*u_; print('beam rms',x.std(),z.std(),'axis',xe[[0,-1]],h_.classname); nA=.6022
# fibre wrap: 12 g published; Geant4 material CFRP: C .9486?, H .0207, O .. taken as 2.07 % H, 7 % O, rest C, 1.55 g/cm3
rho=1.55; fH,fO=.0207,.0826; fC=1-fH-fO
def cap(k):   # k=0 free, 1 bound
    sH,sC,sO,sAl,sHe=[(20.5,82.),(4.74,5.55),(3.76,4.23),(1.41,1.50),(3.1,6.0)][0][k],(4.74,5.55)[k],(3.76,4.23)[k],(1.41,1.50)[k],(3.1,6.0)[k]
    r=np.hypot(x-2.2+12.2,z-1.2+5.7); T=np.ones((len(x),len(Em))); o=dict(He=0.,Al=0.,CFRP=0.,absHe=0.); dz=.25
    nHe=62.7e-3/3.016*nA; nAl=2.70/26.98*nA
    for y in np.arange(-36,52,dz)+dz/2:
        g=r<np.interp(y,zg,rg,left=0,right=0); a=(r<np.interp(y,zv,ra,left=0,right=0))&~g; c=(r<np.interp(y,zv,rw,left=0,right=0))&~a&~g; S=rho*nA*(fH/1.008*sH+fC/12.01*sC+fO/16*sO)
        s=(g*nHe*sHe+a*nAl*sAl+c*S)[:,None]; ab=(g*nHe*5333+a*nAl*.231+c*rho*fH/1.008*nA*.3326)[:,None]*sv; q=(s+ab)*dz/10; P=T*(1-np.exp(-q)); sh=np.where(s+ab>0,1/(s+ab+1e-30),0)
        for nm,m,ss in(('He',g,nHe*sHe),('Al',a,nAl*sAl),('CFRP',c,S)): o[nm]+=(P*sh*(m*ss)[:,None]*wE).sum()/len(x)
        o['absHe']+=(P*sh*(g*nHe*5333)[:,None]*sv*wE).sum()/len(x); T*=np.exp(-q)
    return {a:round(float(b),4) for a,b in o.items()}
for k in(0,1): print('capsule',('free','bound')[k],cap(k))
from matplotlib.path import Path; ln=[l for l in open('../../holistic3/room/model/r3_b4n.txt') if l.startswith('b4h_plate')][0].split('|')[7].split(); n_=int(ln[2]); P_=np.array(ln[3:3+2*n_],float).reshape(-1,2); hx=P_; print('plate polygons header',ln[:3],'points',len(ln[3:])//2); q_=np.array(ln[3:3+2*(len(ln[3:])//2)],float).reshape(-1,2)
bx,bz=x-2.2,z-1.2; pl=Path(P_).contains_points(np.c_[bx,-bz])|Path(P_).contains_points(np.c_[bx,-bz]); pl&=np.hypot(bx+23,bz-1.3)>32.5
r=np.hypot(x-2.2+22,z-1.2-1.3); f=(r<30.25).mean(); nb=2.52/55.25*nA
for k in(0,1):
    sB,sC=(4.3,5.2)[k],(4.74,5.55)[k]; S=nb*(4*sB+sC); A=nb*4*.199*3840*sv; p=S/(S+A)*(1-np.exp(-(S+A)*.25))
    print('B4C disc beam share %.3f scattered %.4f absorbed %.4f'%(f,f*(p*wE).sum(),f*(A/(S+A)*(1-np.exp(-(S+A)*.25))*wE).sum()))
    print('B4C holder plate, beam share %.3f, scattered %.4f'%(pl.mean(),pl.mean()*(1-np.exp(-.147*nA*(fH/1.008*(20.5,82)[k]+fC/12.01*sC+fO/16*(3.76,4.23)[k])))))
air=1.205e-3; L=40.; print('air, 40 cm: free %.4f bound %.4f'%tuple(air*L*nA*(.755/14*a+.232/16*b+.013/40*.65) for a,b in((10.,3.76),(11.5,4.23))))
