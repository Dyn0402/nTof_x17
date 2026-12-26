"""et2.py -- systematic variations and closure of the energy x time fit: gain drift, capture spectrum that changes with time, 9Li, 13B, energy range, 8Li shape -> et_syst.csv"""
from et import *
import et
SM=(.3,12.,.05); rows=[]
def add(l,o,b=None): rows.append(dict(what=l,tau=o['tau'],err=o['err'],A8=o['a8'],eA8=o['ea8'],cos=o['k'],chi2=o['chi2'],ndf=o['ndf'])); sh(l,o); return o
d=prep(ED,(20,79)); b=add('base',fitET(d,smooth=SM)); T=b['T']; tm=(T[1:]+T[:-1])/2
def withN(N,**k): e=dict(d); e['N']=N; return fitET(e,smooth=SM,**k)
# 1. response drift: a gain error eps(t)=x*exp(-(t-20)/tr) moves the spectra of 12B, captures and cosmics; removed from the data at first order
def flux(dd,o):
    """d(counts)/d(ln gain) per bin and time from the fitted components: E_lo n(E_lo) - E_hi n(E_hi)"""
    E=dd['E']; w=np.diff(E); c=np.sqrt(E[1:]*E[:-1]); out=0
    for S,g in((o['S12'],expo(T,o['tau'])),(np.maximum(o['Sc'],1e-9),o['g']),(o['s8']*o['a8']*dd['x8']+dd['cos'],np.diff(T))):
        f=E*np.exp(np.interp(E,c,np.log(np.maximum(S/w,1e-12)),left=np.nan)); f[0]=E[0]*(S/w)[0]; f[-1]=0; out=out+(f[:-1]-f[1:])[:,None]*g
    return out
d33=prep(ED[2:],(20,79)); RLs=et.RL; o33=add('from 3.3 MeV',fitET(d33,smooth=SM)); X=flux(d33,o33)
def fitd(dd,X,h,**k):
    """profile the drift amplitude x (per cent) with prior 0 +- 1 %"""
    xs=np.linspace(-3,3,7); r=[]
    for x in xs: e=dict(dd); e['N']=np.maximum(dd['N']-x*.01*X*h,0); o=fitET(e,smooth=SM,**k); r.append((o['chi2'],o['tau'],o['err'],o))
    c=np.array([q[0] for q in r]); p=np.polyfit(xs,c,2); xb=-p[1]/2/p[0]; ex=p[0]**-.5; t=np.polyfit(xs,[q[1] for q in r],1); return xb,ex,t[0],np.polyval(t,xb),r
for tr in(10.,30.):
    xb,ex,sl,tt,r=fitd(d33,X,np.exp(-(tm-20)/tr)); print(f'gain drift, recovery {tr} ms: x = {xb:+.2f}+-{ex:.2f} % at 20 ms; dtau/dx {sl:+.3f} ms per %; tau at best x {tt:.3f}'); rows.append(dict(what=f'gain drift {tr:.0f} ms, best {xb:+.2f}+-{ex:.2f} %',tau=tt,err=abs(sl)*ex,A8=sl))
# 2. capture spectrum hardening with time: Sc(E)(1+k (E-4.5)/2 ln(t/20)); 
cap=(b['Sc'][:,None]*b['g'])*((np.sqrt(ED[1:]*ED[:-1])-4.5)/2)[:,None]*np.log(tm/20)
xs=np.linspace(-.6,.6,7); r=[withN(np.maximum(d['N']-x*cap,0)) for x in xs]; c=np.array([o['chi2'] for o in r]); p=np.polyfit(xs,c,2); xb,ex=-p[1]/2/p[0],p[0]**-.5; s=np.polyfit(xs,[o['tau'] for o in r],1); print(f'capture hardening k={xb:+.2f}+-{ex:.2f}, dtau/dk {s[0]:+.3f}, tau at best {np.polyval(s,xb):.3f}'); rows.append(dict(what=f'capture spectrum hardens, k {xb:+.2f}+-{ex:.2f}',tau=np.polyval(s,xb),err=abs(s[0])*ex))
# 3. 9Li, 13B
s8=b['s8'][:,None]
for a9 in(.7,1.5): add(f'9Li {a9} Hz at zero time',withN(d['N']-a9*d['x8']*.94/1.04*s8*expo(T,257.2)))
add('13B 1.1 % of 12B',withN(d['N']-.011*b['S12'][:,None]*expo(T,24.76)*29.1/24.76))
add('12N 1e-3 of 12B',withN(d['N']-.001*b['S12'][:,None]*expo(T,15.87)*29.1/15.87))
# 4. 8Li spectrum
et.RL=RLs*np.linspace(1.1,.8,len(ED)-1); RLsoft=et.RL
add('8Li softer by 30 % over the range',fitET(d,smooth=SM,R=RLsoft)); add('8Li spectrum from Geant4 bins',fitET(d,smooth=SM,R=(lambda z:z['8Li'][0]/z['12B'][0])(np.load('sim.npz'))))
add('cosmics gain +1 sigma',fitET(prep(ED,(20,79),cosm=offg(1.)),smooth=SM)); add('cosmics gain -1 sigma',fitET(prep(ED,(20,79),cosm=offg(-1.)),smooth=SM))
add('end 65 ms',fitET(prep(ED,(20,65)),smooth=SM)); add('end 72 ms',fitET(prep(ED,(20,72)),smooth=SM)); add('without > 13 MeV bin',fitET(prep(ED[:-1],(20,79)),smooth=SM)); 
F=np.array([3.3,4.1,5.1,6.5,8.5,10.5,13]); add('coarse energy bins',fitET(prep(F,(20,79)),smooth=SM,ecap=8.4)); add('fine energy bins',fitET(prep(np.r_[np.arange(2.5,8.51,.2),9.5,10.5,13,20],(20,79)),smooth=SM))
# 5. closure
rng=np.random.default_rng(5)
for tt in(28.4,29.142,29.73):
    for lab,tail in(('own g',b['g']),('power law',powr(T,4.1,20.)/powr(T,4.1,20.).sum()*b['g'].sum())):
        m=b['S12'][:,None]*29.26/tt*0+b['S12'][:,None]*expo(T,tt)+b['Sc'][:,None]*tail+((d['cos']*b['k']+d['acc'])[:,None]+11.3*d['x8']*s8)*np.diff(T); q=[]
        for i in range(12): o=withN(rng.poisson(m).astype(float),a8=(11.3+rng.normal()*1.3*0,1.3)); q.append((o['tau'],o['err'],o['chi2']))
        q=np.array(q); print(f'toys {tt} {lab}: mean {q[:,0].mean():.3f}+-{q[:,0].std()/12**.5:.3f} rms {q[:,0].std():.3f} err {q[:,1].mean():.3f} chi2 {q[:,2].mean():.0f}')
pd.DataFrame(rows).to_csv('et_syst.csv',index=False)
g4=powr(T,4.,20.); g4*=b['g'][:5].sum()/g4[:5].sum(); print('g/power 4:',(b['g']/g4)[::3].round(2)); print('capture share 3.3-7.5 at 20,25,30,40',[(b['Sc'][2:9].sum()*b['g'][i]/b['mu'][2:9,i].sum()).round(3) for i in(0,5,10,20)]); print('S12/sim',np.round(b['S12']/b['S12'][2:9].sum()/(np.load('sim.npz')['12B'][0]/np.load('sim.npz')['12B'][0][2:9].sum()),3)); print('Sc',(b['Sc']/b['Sc'].sum()).round(4)); print('12B per nominal pulse 3.3-7.5',b['S12'][2:9].sum()*b['tau']/QQ.sum())
