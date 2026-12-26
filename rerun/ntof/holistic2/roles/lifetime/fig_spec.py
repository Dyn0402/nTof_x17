"""fig_spec.py -- spectrum of the late triggers against the 12B simulation, and the end-point scan -> fig_b12_spectrum.png/.pdf"""
import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False})
Z=np.load('spec2_scan.npz'); E=Z['EE']; k=slice(1,13); w=np.diff(E)[k]; c=((E[1:]+E[:-1])/2)[k]; y=Z['NET'].sum(0)[k]; e=np.sqrt(Z['VAR'].sum(0)[k]); f=slice(1,12)
def tot(M): return sum(M[b]*Z['NET'][b][f].sum()/M[b][f].sum() for b in range(8))[k]
m,m2=tot(Z['M']),tot(Z['M10']); fg,ax=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw=dict(width_ratios=[1.35,1])); a=ax[0]
a.axvspan(7.72,13,color='#e8e2f3',lw=0); a.text(7.95,y.max()/w[0]*.75,'above every capture $\\gamma$ line\nof aluminium (7.72 MeV)',fontsize=9,color='#6a4c93')
a.errorbar(c,y/w,e/w,xerr=w/2,fmt='o',ms=4,color='#2c6fbb',lw=1,label='data, 40–79 ms, cosmic rays subtracted'); st=lambda v,**q:a.stairs(v/w,E[1:14],baseline=None,**q); st(m,color='k',lw=1.3,label='simulated $^{12}$B electrons, Q = 13.37 MeV'); st(m2,color='#c0562b',lw=1.2,ls='--',label='the same with an end point of 10.4 MeV')
a.set_yscale('log'); a.set_ylim(max(y.min()/w[-1],50)*.4,y.max()/w[0]*2.5); a.set_xlabel('energy in a plastic bar [MeV]'); a.set_ylabel('triggers per MeV'); a.legend(frameon=False,fontsize=9,loc='lower left'); a=ax[1]
R1,R2=Z['R1'].sum(0),Z['R2'].sum(0); a.plot(Z['lo'],R1,'s-',ms=3.5,color='#c0562b',lw=1,label='reweighted decays'); a.plot(Z['hi'],R2,'o-',ms=3.5,color='#2c6fbb',lw=1,label='stretched decays'); a.axvline(13.37,color='k',ls='--',lw=1); a.text(13.5,R1.max()*.5,'evaluated\n13.37 MeV',fontsize=9); a.set_yscale('log'); a.set_xlabel('assumed end point [MeV]'); a.set_ylabel('$\\chi^2$ of all bars (79 dof)'); a.legend(frameon=False,fontsize=9,loc='lower left')
[a.grid(alpha=.18) for a in ax]; fg.tight_layout(); fg.savefig('fig_b12_spectrum.png',dpi=170); fg.savefig('fig_b12_spectrum.pdf')
