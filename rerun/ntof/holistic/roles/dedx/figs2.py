import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'figure.figsize':(6.6,4.4),'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.dpi':150,'figure.constrained_layout.use':True}); cA,cC,cS='#1f77b4','#d1622b','#555555'
# scattering truth and bend resolution
S=pd.read_csv('scat_truth.csv'); B=pd.read_csv('bend_res.csv'); f,ax=plt.subplots(); ax.plot(B.ke,B.true_sag,'-',c=cS,label='true bend, Geant4 (68 % half-width)')
for v,c,m in (('x',cA,'o'),('y',cC,'s')): r=B['res_'+v]; ax.errorbar(B.ke*(1.02 if v=='y' else .98),r,1.25*r/np.sqrt(2*B.n),fmt=m,c=c,ms=4,label=f'error of the fitted bend, {v} view')
ax.axvspan(4.5,13,color='#999999',alpha=.12,lw=0); ax.text(7.6,2.0,'electrons that\ncan trigger',ha='center',fontsize=9.5); ax.set(xscale='log',yscale='log',xlabel='electron kinetic energy at the gas [MeV]',ylabel='middle-to-end displacement of the track [mm]',ylim=(.04,4)); ax.set_xticks([.5,1,2,5,10],['0.5','1','2','5','10']); ax.set_yticks([.05,.1,.2,.5,1,2],['0.05','0.1','0.2','0.5','1','2']); ax.legend(loc='lower left',fontsize=9.5); f.savefig('fig_bend.png'); plt.close(f)
# lever arm with the digitised overall width and the 14 mrad resolution
O=pd.read_csv('lever_cmp_0.014.csv'); f,ax=plt.subplots()
for s,c,l in (('data A 12B',cA,'data A, t ≥ 25 ms'),('data C 12B',cC,'data C, t ≥ 25 ms')): d=O[(O.s==s)&(O.view=='h')]; ax.errorbar(d.E,1e3*d.s68,1e3*d.e,fmt='o',c=c,ms=4,label=l)
for s,ls,l in (('sim 12B','-','Geant4 ¹²B from the capsule'),('sim cap','--','Geant4 captures')): d=O[(O.s==s)&(O.view=='h')]; ax.errorbar(d.E,1e3*d.s68,1e3*d.e,ls=ls,c=cS,lw=1.3,elinewidth=.8,label=l)
ax.set(xlabel='energy in the plastic bar [MeV]',ylabel='track direction − line to the capsule,\nhorizontal, 68 % half-width [mrad]',ylim=(40,110)); ax.legend(); f.savefig('fig_lever.png'); plt.close(f)
# charge per path spectra
H='/media/dylan/data/x17/calorimetry/heed/'; f,ax=plt.subplots(); b=np.linspace(0,5,101); x=.5*(b[1:]+b[:-1]); h=np.load(H+'e-_8_th0.npz')['n_e']; hh=np.histogram(h/np.median(h),b)[0]/len(h)/.05; ax.plot(x,hh,c=cS,label='Heed, 8 MeV electrons, no detector'); R=np.random.default_rng(0)
for a,c in (('A',cA),('C',cC)):
    d=pd.read_parquet(f'lnq_{a}.parquet'); q=np.exp(d.l2-d.l2.median()); n=np.histogram(q,b)[0]; ax.errorbar(x,n/len(q)/.05,np.sqrt(n)/len(q)/.05,fmt='.',ms=4,c=c,label=f'data {a}, t ≥ 25 ms, gain map applied'); 
q=np.exp(d.l2-d.l2.median()).to_numpy(); t=R.choice(q,10**6)+R.choice(q,10**6); ax.plot(x,np.histogram(t,b)[0]/1e6/.05,'--',c=cC,label='two particles (sum of two tracks of C)')
ax.set(yscale='log',ylim=(1e-3,3),xlabel='charge per path length / median',ylabel='probability density'); ax.legend(fontsize=9.5); f.savefig('fig_charge.png'); plt.close(f)
# heavy + unrelated against time
F=pd.read_csv('gain_flash.csv'); U=pd.read_csv('unrel.csv'); f,ax=plt.subplots(2,1,figsize=(6.6,6.4),sharex=True); mid=lambda s:s.str.extract(r'\((\d+), (\d+)\]').astype(float).mean(axis=1)
for a,c in (('A',cA),('C',cC)):
    d=F[F.arm==a]; ax[0].errorbar(d.ms,100*d.f5,100*np.sqrt(d.f5/d.n),fmt='o',ms=4,c=c,label=f'{a}'); u=U[U.arm==a]; ax[1].plot(mid(u.b),100*u.unrel_share,'o-',ms=4,c=c,label=a)
ax[0].set(ylabel='own-triggered tracks with\n> 5 × median charge [%]'); ax[1].set(ylabel='unrelated tracks among\nown-triggered tracks [%]',xlabel='time since the flash [ms]',xscale='log'); ax[1].set_xticks([3,5,10,20,50],['3','5','10','20','50']); ax[0].legend(); ax[1].legend(); f.savefig('fig_heavy_time.png'); plt.close(f)
# wall groups
o=pd.read_csv('outer.csv'); f,ax=plt.subplots(); bp=np.array([.158,.140,.131,.120,.105])
for a,c in (('A',cA),('C',cC)): d=o[o.arm==a]; ax.errorbar(bp[:len(d)],d.sigma_mm,d.err,fmt='o',ms=4,c=c,label=a)
ax.plot([0,.17],[0,.17*14/.131],c=cS,lw=1.2,label='∝ 1/(βp), scaled to the middle point'); ax.set(xlim=(0,.17),ylim=(0,19),xlabel='simulated 1/(βp) of the plastic-energy bin [1/MeV]',ylabel='width of the edge between two wall groups [mm]'); ax.legend(); f.savefig('fig_outer.png'); plt.close(f)
