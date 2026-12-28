"""b478.py -- absolute check with the 478 keV line: pulses at 0.17-0.30 MeV per nominal pulse with B4C, data against 4.13e6 captures x 0.94 x efficiency of escale's 478 keV sample; disc self-absorption by hand"""
import sys,numpy as np,pandas as pd; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import ll; rng=np.random.default_rng(1)
P=pd.read_csv(ll.H+'tables/plastic.csv').set_index('bar'); G=pd.read_csv('gains_c.csv').set_index(['per','bar']); a,n=ll.sim('b_cap'); z=np.load('r_224450.npz'); TE,AE=z['TE'],z['AE']; i,j=np.searchsorted(TE,[1.0079,20.2]); print('photons',n)
# self absorption: capture plane = lower face (depth ~0.1 mm), disc 2.5 mm, mu(478 keV)=0.0850*2.52/cm ; upward elevation angles seen by arms
V=np.radians(np.linspace(-35,35,141)); ph=np.linspace(0,2*np.pi,24,endpoint=False); mu=.0850*2.52
def esc(th,r0=12.,R=30.25): return np.mean([1. if th<=0 else np.exp(-mu/10*min(2.4/np.sin(th),(-r0*np.cos(p)+np.sqrt(R*R-(r0*np.sin(p))**2))/np.cos(th))) for p in ph])
print('escape: elevation 5,10,20,30 deg',[round(esc(np.radians(t)),2) for t in(5,10,20,30)])
inv={v:k for k,v in ll.SIM.items()}; tot=[0,0]
for b in ll.BARS:
    x=ll.bars(a,[inv[ll.ARM.index(b[0])]],'LR'[int(b[1])-1]); e=np.concatenate([ll.smear(ll.light(x),rng.normal(size=len(x)),P.a[b],P.b[b]) for _ in range(4)]); g=G.B.get(('B4C',b),np.nan); g=G.H['B4C',b] if not g==g else g; h=np.r_[0,np.cumsum(z['H_'+b][i:j].sum(0))]; o=[]
    for lo,hi in((.17,.23),(.2,.3)):
        d=np.diff(np.interp(ll.mv(np.array([lo,hi]),g*P.k[b],P.c[b]*g),AE,h))[0]/z['Q_'+b[0]]; bg=0; m=((e>lo)&(e<hi)).sum()/4/n*4.133e6*.94; o+=[round(d),round(m),round(d/m,2)]
        if hi==.3 and b!='D2': tot[0]+=d; tot[1]+=m
    print(b,round(g,3),o)
print('7 bars, before self-absorption: data/prediction',tot[0]/tot[1])
