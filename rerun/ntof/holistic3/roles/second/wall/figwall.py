import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt,sys; sys.path.insert(0,'wall')
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False}); K='#333333';B='#2a6fbb';O='#d9822b';G='#3a9a6b'
f,ax=plt.subplots(1,3,figsize=(14.5,4.7))
EB=[2,2.5,3,3.6,4.4,5.2,6.4,7.2]; D=[.060,.107,.146,.157,.134,.087,.047]; d=pd.read_parquet('wall/clu2.parquet'); d=d[d.cfg.isin(['he','w20'])]; x=[(a+b)/2 for a,b in zip(EB[:-1],EB[1:])]; P=[];e=[]
for a,b in zip(EB[:-1],EB[1:]): q=d[(d.E>=a)&(d.E<b)]; p=q.w[q.hit].sum()/q.w.sum(); P.append(p); e.append(np.sqrt((q.w[q.hit]**2).sum())/q.w.sum())
ax[0].plot(x,D,'o-',c=K,label='data, $^3$He production, 1.2–20 ms'); ax[0].errorbar(x,P,e,fmt='s-',c=B,capsize=2,label='Geant4 (role room), plate behind the bars'); ax[0].set(xlabel='energy in the plastic [MeV]',ylabel='P(wall pulse | plastic pulse)',ylim=(0,.22),title='Early pulses: about a factor 2 missing'); ax[0].legend(frameon=False,fontsize=9)
from mixv import rd
pl=['board','near','cap','front']; X=np.arange(4); 
for j,(t,c,l) in enumerate((('L',B,'plate behind the bars (standard)'),('M_noout',O,'plate removed'),('W_win',G,'plate in front of the bars'))):
    r=[rd(f'{t}_{p}_7.7') for p in pl]; ax[1].errorbar(X+(j-1)*.18,[a[1]/a[0] for a in r],[a[1]/a[0]/a[3]**.5 for a in r],fmt='o',c=c,capsize=2,label=l)
ax[1].set_xticks(X,['readout board','close to\ncapsule','capsule','wall front']); ax[1].set(ylabel='P(wall pulse | plastic 3–7 MeV)',ylim=(0,.68),title='Geant4: 7.7 MeV photons by place'); ax[1].legend(frameon=False,fontsize=9,loc='upper left')
ax[2].axvspan(.120,.146,color='#dddddd',lw=0); ax[2].errorbar([.133],[.12],[.02],fmt='o',c=K,capsize=3); ax[2].annotate('data',(.133,.12),(.136,.15))
ax[2].plot([.071],[.19],'o',c=B); ax[2].annotate('standard',(.071,.19),(.062,.205),color=B)
ax[2].plot([.119,.140],[.24,.24],'o-',c=O); ax[2].annotate('plate removed',(.119,.24),(.112,.255),color=O); ax[2].plot([.164,.190],[.09,.08],'o-',c=G); ax[2].annotate('plate in front',(.164,.09),(.157,.055),color=G)
ax[2].set(xlim=(.04,.21),ylim=(0,.32),xlabel='P(wall pulse | plastic 3–7 MeV)',ylabel='share of the pairs with a chamber track',title='No variant fits both numbers')
f.tight_layout(); f.savefig('fig_wall.png',dpi=140)
