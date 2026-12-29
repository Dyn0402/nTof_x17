"""betachk.py -- Geant4's 12B beta spectrum (beta12.txt, 1e6 decays) against an allowed spectrum with point Fermi function and the four branches; size of the terms Geant4 does not have (weak magnetism +.5 %/MeV, literature value from memory; outer radiative correction) on the yield against the cut. -> beta.csv"""
from sl import *; from scipy.special import gamma as G
me=.51099895; al=1/137.036; T=np.loadtxt('beta12.txt'); T=T[T>.0]; ed=np.arange(0,13.5,.5); h=np.histogram(T,ed)[0]; g=np.linspace(1e-3,13.4,13400)
def spec(Q,T): 
    E=T+me; p=np.sqrt(E*E-me*me); Z=6; s=np.sqrt(1-(al*Z)**2); eta=al*Z*E/p; R=.0029*12**(1/3)*1.; F=2*(1+s)*(2*p/me*.426*al*12**(1/3))**(2*(s-1))*np.exp(np.pi*eta)*abs(G(s+1j*eta))**2/G(2*s+1)**2; return np.where(T<Q,F*p*E*(Q-T).clip(0)**2,0)
def rad(Q,T):   # Sirlin g(E,E0) without the constant
    from scipy.special import spence
    E0=Q+me; E=T+me; b=np.sqrt(1-(me/E)**2); L=np.arctanh(b); mp=938.27; x=(E0-E).clip(1e-6); return al/2/np.pi*(3*np.log(mp/me)-.75+4*(L/b-1)*(x/(3*E)-1.5+np.log(2*x/me))+4/b*(-spence(1-2*b/(1+b)))*-1*-1+L/b*(2*(1+b*b)+x*x/(6*E*E)-4*L))
br=[(98.216,13.3694),(1.182,8.92958),(.54,5.71533),(.062,3.0694)]; f=0; fr=0
for w,Q in br: s=spec(Q,g); s/=s.sum(); f=f+w*s; fr=fr+w*s*(1+rad(Q,g))
m=np.histogram(g,ed,weights=f/f.sum())[0]*len(T); c=(ed[1:]+ed[:-1])/2; r=h/m; print('mean T: Geant4 %.4f, allowed %.4f MeV'%(T.mean(),(g*f).sum()/f.sum())); print('Geant4/allowed',dict(zip(c,r.round(3)))); print('chi2',(((h-m)**2/m)[m>50]).sum().round(1),(m>50).sum())
wm=1+.005*(g-6.); print('radiative factor rel. to 6 MeV',{e:round(float(np.interp(e,g,fr/f)/np.interp(6.,g,fr/f)),4) for e in(2,4,6,8,10,12)})
pd.DataFrame(dict(T=c,g4=h,allowed=m)).to_csv('beta.csv',index=False)
# effect on yield vs cut: reweight events by beta_ke
import rfit as F; k=pd.read_csv('resp_2_K.csv').set_index('bar'); o=[]
for t in(1,2):
    e=pd.read_parquet(X+f'nosheet/sim/drawn_{t}_events.parquet',columns=['event','beta_ke']); a=pd.read_parquet(X+f'nosheet/sim/drawn_{t}_arms.parquet',columns=['event','arm','pL','pR','wall_max']); o.append(a.merge(e,on='event'))
a=pd.concat(o); a=a[(a.wall_max>.35)&a.beta_ke.notna()]; E=a[['pL','pR']].max(axis=1).to_numpy(); z=np.random.default_rng(1).normal(size=len(E)); E=S._pearson(E,z,.2,.09); b=a.beta_ke.to_numpy(); W=dict(weak_magnetism=1+.005*(b-6),radiative=np.interp(b,g,fr/f),no_branches=np.interp(b,g,spec(13.3694,g)/f)); 
for n,w in W.items(): q=[(w*(E>c)).sum()/(E>c).sum() for c in(2.4,3.3,4,5,6,7)]; print(n,'simulated rate above 3.3 4 5 6 7 rel. to 2.4 MeV:',np.round(np.array(q[1:])/q[0]-1,4))
