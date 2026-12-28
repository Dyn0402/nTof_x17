import numpy as np,rf,brfit,peakfit
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
Y,TE=brfit.load(['224570'],'PSS',3,13);fig,ax=plt.subplots(2,3,figsize=(12,7));H=[]
for a,w in zip(ax.flat,[brfit.W[0],brfit.W[2],brfit.W[4]]):
    q,e,c2,nd,T,v,m,b=brfit.one(Y,TE,w);a.errorbar(T,v/b,np.sqrt(v)/b,fmt='.',color='#444');a.plot(T,m/b,color='#c44');a.set(title=f'³He run, bromine {w[0]} eV',xlabel='time after the flash (µs)',ylabel='plastic singles / smooth curve')
Y2,TE=peakfit.load(['224355','224363','224367','224401'],f=('PSS',))
for a,p in zip(ax.flat[3:],peakfit.P[:2]):
    q,e,c2,nd,T,v,m,b=peakfit.fit(Y2,TE,p,starts=(19.6,19.75));a.errorbar(T,v/b,np.sqrt(v)/b,fmt='.',color='#444');a.plot(T,m/b,color='#c44');a.set(title=f'MArEx target, {p[0]}',xlabel='time after the flash (µs)',ylabel='plastic singles / smooth curve')
a=ax.flat[5];L=[('Br 35.8 eV',19.641,.005),('Br 53.7',19.644,.004),('Br 101',19.683,.010),('Br 135.5',19.659,.010),('Br 239',19.673,.007),('Br 318',19.625,.012),('Al 5.9 keV (³He, 2 runs)',19.746,.030),('Al 5.9 keV (MArEx)',19.696,.010),('Mn 337 eV (MArEx)',19.739,.049),('monitor + photos − 35 mm',19.59,.06)]
for i,(l,h,e) in enumerate(L): a.errorbar(h,-i,xerr=e,fmt='o',color='#36c' if i<9 else '#c60');
a.set_yticks([-i for i in range(len(L))],[l[0] for l in L]);a.axvspan(19.62,19.68,color='#ddd');a.axvline(19.5,color='k',ls=':');a.set(xlabel='height above the target centre (m)',xlim=(19.45,19.85));plt.tight_layout();plt.savefig('fig_height.png',dpi=130)
