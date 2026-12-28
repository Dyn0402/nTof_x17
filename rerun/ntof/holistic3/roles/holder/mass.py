"""mass.py: outline of plate, opening, disc and arm in the hall frame; masses in the beam; share of the slow beam on the disc against offset and diameter; mechanics -> geom.json, share.csv, mass.csv, mech.csv"""
import io,contextlib,json,numpy as np,pandas as pd,uproot
from matplotlib.path import Path
from mirror import *
ng=16; rng=np.random.default_rng(1)
o,_=fit2(D=60.5); p=o.x; q=p[ng:].reshape(4,6)[0]; f,h=p[0],p[4]
def back(uv,hh):  # ray through photo point -> plane at height hh, hall (x,z)
    out=[]
    for c in np.atleast_2d(uv): s=least_squares(lambda g:proj(q,f,[g[0],g[1],hh])[0]-c,[0,0]).x; out.append(-s)
    return np.array(out)
b1=lambda a:np.array(a)*s+np.array([850,1600]); e1=lambda a:np.array(a)/4+np.array([1000,1650])
plate=back(b1([(690,580),(725,520),(765,490),(975,440),(1275,585),(1440,725),(1460,790),(1280,1195),(1145,1290),(1100,1240),(1062,1327),(985,1300),(580,1122),(537,945)]),h)
arm=back(e1([(290,40),(1600,770),(1395,1137),(75,395),(40,290),(150,70)]),h-2); L1=L['180727866']; op=np.array(L1['open']['q']); dc=np.array(L1['disc']['q'])
oc=back(op[:2],h)[0]; edge=back([op[:2]+[op[2],0]],h)[0]; Ro=np.hypot(*(edge-oc)); cd=back(dc[:2],h+3)[0]; W0=back([xy('180727866',W['180727866'])],h+6)[0]
print('disc',cd.round(1),'opening',oc.round(1),'D',round(2*Ro,1),'washer',W0.round(1)); area=lambda P:.5*abs(np.dot(P[:,0],np.roll(P[:,1],1))-np.dot(P[:,1],np.roll(P[:,0],1)))
Ap=area(plate)-np.pi*Ro**2; print('plate extent',np.ptp(plate@np.array([[1,1],[-1,1]])/2**.5,axis=0).round(1),'extent xz',np.ptp(plate,axis=0).round(1),'net area mm2',round(Ap))
side=[np.hypot(*(plate[i]-plate[i-1])) for i in range(len(plate))]; print('sides',np.round(side,1))
# narrowest web between opening and plate edge
t=np.linspace(0,1,200)[:,None]; per=np.concatenate([plate[i-1]+t*(plate[i]-plate[i-1]) for i in range(len(plate))]); print('narrowest web',round((np.hypot(*(per-oc).T)-Ro).min(),1))
with contextlib.redirect_stdout(io.StringIO()):
    import beamden as B
    n,e=__import__('ear2_beam.flux',fromlist=['x']).per_pulse()
fr=uproot.open(B.D+'ear2_profile_july2021_L19.3.root'); b=fr['bands'].arrays(library='np'); c=np.sqrt(np.maximum(e[1:]*e[:-1],1e-30)); H=0
for i,lo,hi in zip(b['band'],b['e_lo'],b['e_hi']):
    m=(c>max(lo,2e-3))&(c<min(hi,1.)); w=n[m].sum()
    if w>0: hh,X,_=fr[f'prof_{i:03d}'].to_numpy(); hh=np.clip(hh,0,None); H=H+w*hh/hh.sum()
H=H/H.sum(); X=10*(X[1:]+X[:-1])/2; gx,gz=np.meshgrid(X,X,indexing='ij'); D=B.dens(19.475,(0,0),1.,0.); D=D/D.sum()
sub=np.linspace(-.5,.5,5)[:-1]+.1; step=X[1]-X[0]
def slow(cx,cz,R): return np.mean([H[np.hypot(gx+a*step-cx,gz+bb*step-cz)<R].sum() for a in sub for bb in sub])
rows=[]
for Dd in(56,58,60.5,63,64,75.6,90):
    for ang_ in(180,158,90,0):
        d=np.arange(0,70,1.); S=np.array([slow(x*np.cos(np.radians(ang_)),x*np.sin(np.radians(ang_)),Dd/2) for x in d]); g=lambda v:np.interp(-v,-S,d); rows.append(dict(D=Dd,ang=ang_,d_042=g(.42),d_048=g(.48),d_036=g(.36),share18=np.interp(18,d,S),share23=np.interp(23,d,S),share28=np.interp(28,d,S)))
SH=pd.DataFrame(rows); SH.to_csv('share.csv',index=False); print(SH.round(2).to_string())
rho_p,tp,cC=1.55,.95,.916; g=np.arange(-60,60.01,.4); GX,GZ=np.meshgrid(g,g,indexing='ij'); pts=np.c_[GX.ravel(),GZ.ravel()]
from scipy.ndimage import map_coordinates
def DD(M,x0,st): 
    v=map_coordinates(M,[(GX-x0)/st,(GZ-x0)/st],order=1,cval=0); return v/v.sum()
Df=DD(D,-45,.4); Ds=DD(H,X[0],step); R=[]
for lab,(cx,cz) in {'photo':tuple(cd),'photo, axis -5':(cd[0]+5,cd[1]),'photo, axis +5':(cd[0]-5,cd[1]),'32 mm (478 keV), same direction':tuple(cd*32/np.hypot(*cd)),'centred':(0,0)}.items():
    sh=np.array([cx,cz])-cd; r=np.hypot(GX,GZ); inp=Path(plate+sh).contains_points(pts).reshape(GX.shape)&(np.hypot(GX-oc[0]-sh[0],GZ-oc[1]-sh[1])>Ro); ind=np.hypot(GX-cx,GZ-cz)<30.25; ina=Path(arm+sh).contains_points(pts).reshape(GX.shape); a=.16e-2
    r22=r<22; sp=rho_p*tp/10; sd=.252*2.5; sa=2.70*.5
    R.append(dict(case=lab,x=cx,z=cz,plate_g_r22=(inp&r22).sum()*a*sp,plateC_g_r22=(inp&r22).sum()*a*sp*cC,disc_g_r22=(ind&r22).sum()*a*sd,discC_g_r22=(ind&r22).sum()*a*sd*.217,arm_g_r22=(ina&r22).sum()*a*sa,f_plate_fast=(Df*inp).sum(),f_plate_slow=(Ds*inp).sum(),f_disc_fast=(Df*ind).sum(),f_disc_slow=(Ds*ind).sum(),f_arm_fast=(Df*ina).sum(),C_plate_mg=1e3*(Df*inp).sum()*sp*cC,C_disc_mg=1e3*(Df*ind).sum()*sd*.217))
M=pd.DataFrame(R); M.to_csv('mass.csv',index=False); print(M.round(3).T.to_string()); print('plate mass',Ap/100*sp,'g; disc mass',np.pi*3.025**2*sd)
json.dump(dict(plate=plate.round(1).tolist(),arm=arm.round(1).tolist(),opening=oc.round(1).tolist(),Ro=Ro,disc=cd.round(1).tolist(),washer=W0.round(1).tolist(),h=h),open('geom.json','w'))
# arm thickness from the mirror image of its side face
def mpx(P): 
    M_=mpt(np.atleast_2d(np.asarray(P,float)),q[3:6],p[12],p[13],p[14]); return proj(q,f,M_)
P0=np.r_[-arm[:2].mean(0),h]; print('mirror px per mm of height at the arm',(mpx(P0+[0,0,1])-mpx(P0)).round(2),'px per mm along x',(mpx(P0+[1,0,0])-mpx(P0)).round(2))
