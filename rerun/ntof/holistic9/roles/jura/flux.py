# muon intensity at the station by direction, after rock, soil and the hall wall, with multiple scattering. I(az 1 deg, el .25 deg), unit m-2 s-1 sr-1
import numpy as np
from scipy.ndimage import gaussian_filter
A=2.0e-3; B=3.5e-6                                        # GeV per g/cm2, per g/cm2
def cstar(c):
    p=(.102573,-.068287,.958633,.0407253,.817285); return np.sqrt((c**2+p[0]**2+p[1]*c**p[2]+p[3]*c**p[4])/(1+p[0]**2+p[1]+p[3]))
def dI(E,c):                                              # Guan et al. 2015 (modified Gaisser), per cm2 s sr GeV
    s=cstar(c); return .14*(E*(1+3.64/(E*s**1.29)))**-2.7*(1/(1+1.1*E*s/115)+.054/(1+1.1*E*s/850))
def flux(sky,flat=False,lip=1.,wall=117.5,Emin=.3,rock=True,extra=10.,shift_sky=0.,res=3e-3):
    """sky: npz of sky.py. flat: no far terrain. lip: scale of the near soil. Returns el (from -10), I[az,el]"""
    az,el=sky['az'],sky['el']; near=sky['near']*lip; far=np.where(sky['X']-sky['near']>0,sky['X']-sky['near'],0.)
    if flat: far=np.zeros_like(far); 
    X=near+far
    E1=np.geomspace(Emin,3000,70); ne=40; e=np.r_[np.arange(-ne,0)*.25,el]; out=np.zeros((360,len(e)))
    c=np.sin(np.radians(np.maximum(el,.05)))
    for a,b in zip(E1[:-1],E1[1:]):
        Ec=np.sqrt(a*b); Xw=(wall/np.cos(np.radians(el)))[None,:]+X+extra; g=np.exp(np.minimum(B*Xw,50)); E0=(Ec+A/B)*g-A/B
        I=dI(E0,c[None,:])*g*(b-a)*1e4                    # dE0/dE1 = g
        F=np.zeros((360,len(e))); F[:,ne:]=I
        w=(wall/np.cos(np.radians(el)))[None,:]+extra+near; w=np.minimum(w,3e3); E0w=(Ec+A/B)*np.exp(B*w)-A/B
        th=.0136*np.sqrt(w/26.)/np.sqrt(E0w*Ec)           # rms of the projected angle, uses soil and wall only; per elevation band
        tb=np.degrees(np.sqrt(th.mean(0)**2+res**2)); q=np.unique(np.round(np.log(tb),1))
        lab=np.round(np.log(tb),1); S=np.zeros_like(F)
        for k in q:
            m=np.zeros(F.shape[1]); m[ne:]=(lab==k); s=np.exp(k); S+=gaussian_filter(F*m,(s,s/.25),mode=('wrap','constant'),truncate=5)
        out+=S
    return e,out
if __name__=='__main__':
    s=np.load('sky.npz'); e,F=flux(s); e,G=flux(s,flat=True); e,H=flux(s,flat=True,lip=0.); np.savez('fluxes.npz',e=e,F=F,G=G,H=H)
    Ed=np.geomspace(1,3000,400); print('vertical >1 GeV',np.trapezoid(dI(Ed,1.),Ed)*1e4)
    b=[0,2,4,6,8,10,12,15,20,26]
    for n,M in(('mountains+soil',F),('soil only',G),('open',H)):
        print(n)
        for lo in(60,75,85,95,105,240,255,265,275,285):
            hi=lo+(15 if lo in(60,105,240,285) else 10); print('  %d-%d'%(lo,hi),[round(float(M[lo:hi][:,(e>=x)&(e<y)].mean()),3) for x,y in zip(b[:-1],b[1:])])
