"""offs.py -- how captures in the capsule's Al, captures in 3He and the beam path through the fibre (12B) move with the capsule-beam offset; ray trace, straight neutrons with and without removal by scattering, 17 and 40 meV"""
import numpy as np; from capray import *
def full(E,off,scat,lean=(-.02,.111),nr=20000,L=19.75):
    x,z,_,_=beam.sample(nr,np.random.default_rng(5),L=L); x=x+off[0]; z=z+off[1]; N=np.sqrt(1+lean[0]**2+lean[1]**2); g,a=1.08,11.3/10.6; sv=np.sqrt(.0253/E); d=.25; nHe=62.7e-3/3.016*.6022*5333*sv; nAl=2.699/26.98*.6022*.231*sv; sH=np.interp(np.log(E),np.log([.001,.01,.0253,.05,.1,.4,1.]),[115,70,55,45,34,23,21]); wS=1.55*.6022*(.0207/1.008*sH+.8968/12.011*4.75+.0826/16*3.9)
    T=np.ones(nr); al_=he_=fi=0.
    for y in np.arange(-40,56,d)+d/2:
        s=(lean[0]*x+y+lean[1]*z)/N; r=np.sqrt(np.maximum(x*x+y*y+z*z-s*s,0)); R=np.interp(s,zv,ra*a,left=-1,right=-1); G=np.interp(s,zg,rg*g,left=-1,right=-1); he=r<G; al=(r<R)&~he; w=(r<np.where(R>0,R+1.2,-1))&~al&~he
        al_+=(T*al).mean()*nAl*d/10; he_+=(T*he*(1-np.exp(-nHe*d/10))).mean(); fi+=w.mean()*d; T=T*np.exp(-d/10*(he*nHe+al*(nAl+.087*scat)+w*wS*scat))
    return al_,he_,fi
if __name__=='__main__':
    for E in(.017,.04):
        for sc in(0,1):
            b=full(E,(10.9,7.),sc)
            for f in(1.2,1.1,1,.9,.8,.6,.4,.2,0): q=full(E,(10.9*f,7*f),sc); print(E,'scat',sc,'offset %.1f mm'%(12.95*f),'Al %.2f He %.2f fibre %.2f | Al/fibre %.2f'%(q[0]/b[0],q[1]/b[1],q[2]/b[2],q[0]/b[0]/q[2]*b[2]),'abs Al %.2e He %.3f'%q[:2])
