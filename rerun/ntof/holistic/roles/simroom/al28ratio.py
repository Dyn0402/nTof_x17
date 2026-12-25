"""al28ratio.py -- measured / predicted 28Al singles, bounds on the Al captures near the counters, figure fig_al28.png"""
import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from al28pred import *
a=table(); C=['w15','w40','p50']; D=np.array([7.2,5.2,2.58])*TAU; E=np.array([.4,.4,.15])*TAU; th=np.array([.02,.06,.17]); P=a[C].sum().values.astype(float); cap=a.loc['cap',C].values.astype(float); oth=P-cap
r=D/P; es=r*E/D; et=r*th; print('ratio',r.round(2),'+-data',es.round(2),'+-thr',et.round(2)); w=np.array([0,1,2]); 
V=np.diag(es**2+(.1*r)**2)+np.outer([et[0],et[1],0],[et[0],et[1],0])+np.diag([0,0,et[2]**2])+.0; V[0,1]+=es[0]*es[1]; V[1,0]=V[0,1]; I=np.linalg.inv(V); m=(I@r).sum()/I.sum(); d=r-m; print('mean %.2f+-%.2f chi2 %.1f / 2 (10 %% per counter for the shape)'%(m,I.sum()**-.5,d@I@d))
print('largest factor of the non-capsule Al: capsule as simulated',((D-cap)/oth).round(2),' capsule zero',(D/oth).round(2),'+-',(E/oth).round(2))
b=a.drop('cap'); f=b.thermal/b.cap; to=(b[C].mul(f,axis=0)).sum().values.astype(float); print('thermal share of the non-capsule counts',(to/oth).round(2),'factor of the thermal part alone: rest as simulated',((D-cap-(oth-to))/to).round(2),'; everything else zero',(D/to).round(2))
print('captures near counters: thermal',b.thermal.sum().round(0),'all',b.cap.sum().round(0))
S=a.sum(); dat=pd.DataFrame({'w15':[1.62,1.63,1.80,1.81],'w40':[1.10,1.08,1.34,1.40],'p50':[.41,.80,.71,.63]}); er={'w15':.155,'w40':.13,'p50':[.06,.10,.09,.09]}
for c in C: p=np.array([S[c+x] for x in'ABCD'],float)/TAU; q=dat[c].values/p; print(c,'per arm A-D data/pred',q.round(2),'+-',(np.array(er[c])/p).round(2))
plt.rcParams.update({'font.size':10.5}); fg,ax=plt.subplots(figsize=(7,4.4)); x=np.arange(3); ax.bar(x,cap/TAU,.5,color='#2a78d6',label='Geant4, capsule Al'); ax.bar(x,oth/TAU,.5,bottom=cap/TAU+.03,color='#1baf7a',label='Geant4, other Al (frames, plates, mechanics)')
ax.errorbar(x,D/TAU,E/TAU,fmt='o',color='k',ms=5,capsize=3,label='data')
for i in x: ax.text(i+.3,D[i]/TAU,f'data / pred.\n{r[i]:.2f} ± {np.hypot(es[i],et[i]):.2f}',va='center',fontsize=9.5)
ax.set_xticks(x); ax.set_xticklabels(['walls ≥ 15 mV','walls ≥ 40 mV','plastics ≥ 50 mV']); ax.set(ylabel='singles from ²⁸Al per nominal pulse [Hz]',xlim=(-.5,2.9),ylim=(0,11.5)); ax.legend(frameon=False,loc='upper right',fontsize=9.5); ax.grid(axis='y',alpha=.2); [ax.spines[k].set_visible(False) for k in('top','right')]; fg.tight_layout(); fg.savefig('fig_al28.png',dpi=150)
