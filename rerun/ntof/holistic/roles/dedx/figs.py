import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'figure.figsize':(6.6,4.4),'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.dpi':150,'figure.constrained_layout.use':True}); cA,cC,cS='#1f77b4','#d1622b','#555555'
O=pd.read_csv('lever_cmp.csv'); f,ax=plt.subplots()
for s,c,l in (('data A 12B',cA,'data A, t ≥ 25 ms'),('data C 12B',cC,'data C, t ≥ 25 ms')):
    d=O[(O.s==s)&(O.view=='h')]; ax.errorbar(d.E,1e3*d.s68,1e3*d.e,fmt='o',c=c,ms=4,label=l)
for s,ls,l in (('sim 12B','-','Geant4 ¹²B'),('sim cap','--','Geant4 captures')):
    d=O[(O.s==s)&(O.view=='h')]; ax.plot(d.E,1e3*d.s68,ls,c=cS,label=l)
ax.set(xlabel='energy in the plastic bar [MeV]',ylabel='horizontal direction residual, 68 % half-width [mrad]',ylim=(40,110)); ax.legend(); f.savefig('fig_lever.png'); plt.close(f)
r=pd.read_csv('rise.csv'); x=np.array([3.1,3.5,3.95,4.5,5.15,6,7.25,9.5]); f,ax=plt.subplots(); ax.plot(x,100*r['Heed x sim'],c=cS,label='Heed × ¹²B simulation')
for a,c in (('A',cA),('C',cC)): ax.errorbar(x,100*r[f'{a} point'],100*r[f'{a} point e'],fmt='o',ms=4,c=c,label=f'data {a}, t ≥ 25 ms')
ax.set(xlabel='energy in the plastic bar [MeV]',ylabel='median gas charge per path,\nchange from the 4 MeV point [%]'); ax.legend(); f.savefig('fig_rise.png'); plt.close(f)
G=pd.read_csv('gain_env.csv',parse_dates=['t']); f,ax=plt.subplots(2,1,figsize=(6.8,6)); 
for a,c in (('A',cA),('C',cC),('D','#4a9b5e')):
    d=G[G.arm==a]; y=100*(d.g-d.g.median()); q=pd.cut(d.P,np.arange(950,980,2)); m=y.groupby(q,observed=True).agg(['median','std','size']); m=m[m['size']>20]; ax[0].errorbar([i.mid for i in m.index],m['median'],1.25*m['std']/np.sqrt(m['size']),fmt='o-',ms=4,c=c,label=a)
F=pd.read_csv('gain_flash.csv')
for a,c in (('A',cA),('C',cC)): d=F[(F.arm==a)&(F.ms>8)]; ax[1].errorbar(d.ms,100*d.dg,100*d.e,fmt='o',ms=4,c=c,label=a)
ax[0].set(xlabel='station pressure [hPa]',ylabel='gas gain, change from the median [%]'); ax[1].set(xlabel='time since the flash [ms]',ylabel='gas gain relative to 45 ms [%]'); ax[0].legend(); ax[1].legend(); f.savefig('fig_gain.png'); plt.close(f)
