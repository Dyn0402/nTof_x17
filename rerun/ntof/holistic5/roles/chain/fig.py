import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=pd.read_csv('slow56.csv'); D=D[(D.model=='Mn')&(D.hi<=2.5)]; BE=np.r_[D.lo,D.hi.iloc[-1]]; w=np.diff(BE); c=(BE[1:]+BE[:-1])/2; rng=np.random.default_rng(1)
g=pd.read_parquet('dec_nph.parquet'); g=g[(g.A==28)&g.Z.isin([13,14])]; h=0
for k in('p0','p1'):
    e=g[k].to_numpy(float)
    for _ in range(8): h=h+np.histogram(e*(1+np.sqrt(.18**2/np.maximum(e,.05)+.1**2)*rng.normal(size=len(e))),BE,weights=g.w/8)[0]
f,a=plt.subplots(1,2,figsize=(9.6,3.6)); a[0].stairs(h/w,BE,color='#2a6fbb',lw=2,label='Geant4, 3He'); a[0].stairs(2.4*h/w,BE,color='#2a6fbb',ls=':',lw=1.5,label='Geant4 x 2.4'); a[0].errorbar(c,D.n28Al/w,D.e28Al/w,fmt='ko',ms=4,label='data, 28Al (2.24 min)'); a[0].set(xlabel='energy in a bar [MeV]',ylabel='pulses per MeV and 7e12 protons',ylim=(0,None)); a[0].legend(frameon=False,fontsize=8)
T=pd.read_csv('toy_1.5.csv'); y=np.arange(len(T)); a[1].plot(T.r28,y,'o',color='#2a6fbb',label='28Al line, > 1 MeV'); a[1].plot(T.rh,y,'s',color='#c0563b',label='capture photons, 3-7 MeV'); a[1].axvline(1,color='.6',lw=1); a[1].set(yticks=y,yticklabels=T.part,xlim=(0,2.6),xlabel='hand calculation / Geant4, pulses per capture'); a[1].axvline(1/2.4,color='.6',ls=':'); a[1].legend(frameon=False,fontsize=8); f.tight_layout(); f.savefig('fig_chain.png',dpi=130)
print('spectrum ratio',(D.n28Al/h).round(2).tolist(),D.n28Al.sum()/h.sum())
