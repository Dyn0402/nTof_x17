# own muon flux (Reyna 2006 with Chirkin cos*), own energy loss; own lines from stage3_r5
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
sky=np.load('sky.npz'); D=479.2; EMU=.10566
def cs(c): p=(.102573,-.068287,.958633,.0407253,.817285); return np.sqrt((c*c+p[0]**2+p[1]*c**p[2]+p[3]*c**p[4])/(1+p[0]**2+p[1]+p[3]))
def IV(p): l=np.log10(p); return .00253*p**-(.2455+1.288*l-.2555*l**2+.0209*l**3)          # cm-2 s-1 sr-1 GeV-1
def I(p,c): c=cs(c); q=np.maximum(p*c,.3); return c**3*IV(q)
# range table in rock, g/cm2: a=1.9+.08 ln(E/m) MeV, b=3.6e-6 rising
E=np.geomspace(.02,2e4,3000); dE=(1.9+.08*np.log((E+EMU)/EMU)).clip(1.6)*1e-3+(1.5e-6+.55e-6*np.log(E.clip(1))).clip(1e-6,4.2e-6)*E
RG=np.r_[0,np.cumsum(np.diff(E)*.5*(1/dE[1:]+1/dE[:-1]))]
def integ(X,c,pmin=.35):
    """flux above threshold after X g/cm2"""
    emin=np.interp(np.interp(pmin,E,RG)+X,RG,E); p=np.geomspace(1,1e4,300)*max(emin,.3); return np.trapezoid(I(p,c),p)*1e4
EL=np.arange(0,35.01,.25); XG=np.r_[0,np.geomspace(30,8e6,60)]
TAB=np.array([[integ(x,np.sin(np.radians(max(e,.3)))) for x in XG] for e in EL])
def flux(X,near=130.):
    """X[az,el] g/cm2 (nan = opaque) -> I[az,el]"""
    o=np.zeros((360,len(EL)))
    for j in range(len(EL)): o[:,j]=np.interp((X[:,j] if j<X.shape[1] else 0*X[:,0])+near/np.cos(np.radians(EL[j])),XG,TAB[j])
    return o
def smear(F,s=.6):
    from scipy.ndimage import gaussian_filter
    G=np.concatenate([np.zeros((360,20)),F],1); return gaussian_filter(G,(s,s/.25),mode=('wrap','constant'))
ELS=np.r_[np.arange(-20,0)*.25,EL]
def look(F,az,el):
    j=np.clip((el-ELS[0])/.25,0,len(ELS)-1.001); a=j.astype(int); v=j-a; i=np.floor(az-.5).astype(int); u=az-.5-i-0.; return (F[i%360,a]*(1-v)+F[i%360,a+1]*v)*(1-u)+(F[(i+1)%360,a]*(1-v)+F[(i+1)%360,a+1]*v)*u
def flatX(h,he=2.):
    X=np.zeros_like(sky['X']); e=sky['el']; w=np.arange(360)>=180; X[w]=np.where(e<h,1e8,0.); X[~w]=np.where(e<he,1e8,0.); return X
def lines(cut=.09):
    d=pd.read_parquet('off.parquet'); d['tag']=d.tag.astype(str); d=d[d.gated]; a=d[d.arm=='A']; c=d[d.arm=='C']; m=a.merge(c,on=['tag','event_id'],suffixes=('_a','_c')); L=m.p0_z_a-m.p0_z_c
    m['sx']=(m.p0_x_a-m.p0_x_c)/L; m['sy']=(m.p0_y_a-m.p0_y_c)/L; r=np.sqrt(sum(((m[f'd_{v}_{k}']/m[f'd_z_{k}'])-m['s'+v])**2 for v in 'xy' for k in 'ac')); m['r']=r; m=m[r<cut].sort_values('r').drop_duplicates(['tag','event_id'])      # best line per event, quadratic sum
    m['el']=np.degrees(np.arctan(m.sy.abs()/np.hypot(1,m.sx))); m['run']=m.run_a.astype(str); return m
if __name__=='__main__':
    m=lines(); print('lines',len(m),'E',(m.sy>0).sum(),'W',(m.sy<0).sum()); m.to_parquet('lines.parquet')
    b=[0,2,4,6,8,10,12,15,20,26]; print('E',np.histogram(m.el[m.sy>0],b)[0],'W',np.histogram(m.el[m.sy<0],b)[0]); print('vertical >1 GeV',integ(0,1.,1.),' at 85 deg',integ(0,np.sin(np.radians(5)),1.)); import json
    F=np.load('../jura/fluxes.npz'); q=smear(flux(sky['X'],130.)); print('my / jura(open) at el 2 5 8 12 20', [round(TAB[int(e*4)][0]/float(F['H'][90:100,np.argmin(abs(F['e']-e))].mean()),2) for e in(2,5,8,12,20)])
