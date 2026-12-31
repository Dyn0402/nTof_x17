"""calculated: most probable energy loss (PDG Landau-Vavilov with Sternheimer density effect) in 30 mm Ar/iC4H10 90/10 near 960 hPa, muons against 12B electrons"""
import numpy as np
x=3.0*(.9*1.66e-3+.1*2.49e-3)*.945; K=.1535*1e6; I=175.; xi0=K*.46*x
def delta(bg):
    X=np.log10(bg); C,a,m,x0,x1=11.948,.19714,2.9618,1.7635,4.4855; return np.where(X<x0,0,np.where(X>x1,2*np.log(10)*X-C,2*np.log(10)*X-C+a*np.clip(x1-X,0,None)**m))
def mp(bg):
    b2=bg**2/(1+bg**2); xi=xi0/b2; return xi*(np.log(2*511e3*bg**2/I)+np.log(xi/I)+.2-b2-delta(bg))
rng=np.random.default_rng(0)
p=np.logspace(-.3,3,4000)                         # sea-level muon spectrum (Gaisser form with low-energy turnover), GeV
f=(p+3.64/(p**1.29*1+1e-9)*0+3.64)**-2.7*(1/(1+1.1*p/115)+.054/(1+1.1*p/850)); 
wm=f*p; mu=rng.choice(p,20000,p=wm/wm.sum())
Q=13.37; T=np.linspace(.05,Q,2000); E=T+.511; pe=np.sqrt(E**2-.511**2); wb=pe*E*(Q-T)**2
for lo,cut in ((0.5,'T>0.5'),(2,'>2'),(3,'>3'),(4,'>4')):
    for loss in (1.0,2.0):
        t=rng.choice(T,20000,p=wb/wb.sum())-loss; t=t[t>lo]; bg=np.sqrt((t+.511)**2-.511**2)/.511; r=np.median(mp(bg))/np.median(mp(mu/.10566)); print(f'electrons {cut} MeV at chamber after {loss} MeV loss: median beta*gamma {np.median(bg):.1f} (muons {np.median(mu/.10566):.0f}); e/mu charge {r:.3f} = {100*(r-1):.0f} %')
print('xi',xi0,'mp at bg 3.5,10,30,100,1000 keV',(mp(np.array([3.5,10,30,100,1000.]))/1e3).round(2))
