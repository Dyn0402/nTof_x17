import sys,numpy as np
from peakfit import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
fig,ax=plt.subplots(2,2,figsize=(14,9))
for i,p in enumerate(P[:2]):
    for j,f in enumerate((('WAL',),('PSS',))):
        Y,TE=load(sys.argv[2:],f=f);q,e,c2,nd,T,v,m,b=fit(Y,TE,p,starts=(19.4,19.7));a=ax[i,j];a.errorbar(T,v/b,np.sqrt(v)/b,fmt='.',color='k');a.plot(T,m/b,'C3');a.set_title(f'{p[0]} {f} H={q[0]:.3f}+-{e[0]:.3f} chi2 {c2:.0f}/{nd}');a.grid()
plt.savefig(f'pk_{sys.argv[1]}.png',dpi=60,bbox_inches='tight')
