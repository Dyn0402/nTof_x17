"""figs.py -- the figures"""
from lib import *; import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25}); PC,DC='#2a78d6','#d9622b'
F=pd.read_csv('final_eff.csv'); x=F.lo[F.arm=='A']+.5
fig,ax=plt.subplots(1,2,figsize=(9.6,4.2),sharey=True)
for i,a in enumerate('AC'):
    f=F[F.arm==a]
    for c,col,n in (('par',PC,'parasitic'),('ded',DC,'dedicated')):
        e,s=f['eff_'+c].to_numpy(),f['e_'+c].to_numpy(); ax[i].fill_between(x,e-s,e+s,color=col,alpha=.22,lw=0); ax[i].plot(x,e,color=col,lw=1.6,label=f'{n}: adopted efficiency'); ax[i].plot(x,f['acc_'+c],color=col,lw=1,ls=':',label=f'{n}: working channels only'); m=(f['e_cross_'+c]>0)&(f['e_cross_'+c]<.3); ax[i].errorbar(x[m.values]+(.06 if c=='ded' else -.06),f['cross_'+c][m],f['e_cross_'+c][m],fmt='o',ms=3.5,lw=1,color=col,label=f'{n}: electrons crossing A and C')
    ax[i].set(title=f'Chamber {a}',xlabel='time since the flash [ms]',ylim=(-.05,1.3),xlim=(1,20)); ax[i].set_xticks(range(2,21,2))
ax[0].set_ylabel('tracking efficiency relative to > 30 ms'); ax[1].legend(fontsize=7.5,loc='lower right'); fig.tight_layout(); fig.savefig('fig_efficiency.png',dpi=140)
L=pd.read_csv('live2_plot.csv') if 0 else pd.read_csv('live_corrected.csv'); fig,ax=plt.subplots(figsize=(6.6,4.2))
for c,col,n in (('par',PC,'parasitic'),('ded',DC,'dedicated')): l=L[(L.cls==c)&(L.lo>=1.2)&(L.lo<30)]; ax.errorbar((l.lo+l.hi)/2,l.ratio,l.err,fmt='o',ms=4,lw=1,color=col,label=n)
ax.axhline(1,color='.4',lw=1); ax.set(xscale='log',xlabel='time since the flash [ms]',ylabel='measured live fraction / live_fraction.csv',ylim=(.8,1.08)); ax.set_xticks([1.5,2,3,5,8,12,20,30],['1.5','2','3','5','8','12','20','30']); ax.minorticks_off(); ax.legend(); fig.tight_layout(); fig.savefig('fig_live.png',dpi=140)
Q=pd.read_csv('quality.csv'); Q=Q[(Q.half=='all')&(Q.lo>=2)&(Q.n>600)]; W=pd.read_csv('false.csv'); fig,ax=plt.subplots(2,3,figsize=(11,6.2),sharex=True)
for i,a in enumerate('AC'):
    for c,col,n in ((0,PC,'parasitic'),(1,DC,'dedicated')):
        q=Q[(Q.arm==a)&(Q.ded==c)]; t=(q.lo+q.hi)/2; ax[i,0].plot(t,q.sig_x,'o-',ms=3.5,lw=1,color=col,label=n); ax[i,1].errorbar(t,q.slope_x,q.e_slope,fmt='o-',ms=3.5,lw=1,color=col); w=W[(W.arm==a)&(W.ded==c)&(W.lo>=2)&(W.lo<30)&(W.own_in>1)]; ax[i,2].plot((w.lo+w.hi)/2,100*w.no_match,'o-',ms=3.5,lw=1,color=col)
    ax[i,0].plot(t,q.ref_sig_x,color='.4',lw=1,ls='--',label='late tracks, same charge and angle'); ax[i,1].axhline(1,color='.4',lw=1,ls='--'); ax[i,0].set_ylabel(f'{a}: 68 % half width of tan x'); ax[i,1].set_ylabel(f'{a}: slope of tan x against x, rel. to late'); ax[i,2].set_ylabel(f'{a}: tracks off the fired wall group [%]'); ax[i,2].set_yscale('log')
for k in range(3): ax[1,k].set_xlabel('time since the flash [ms]')
ax[0,0].legend(fontsize=8); fig.tight_layout(); fig.savefig('fig_quality.png',dpi=140)
D=pd.read_csv('dx.csv'); D=D[(D.half=='all')&(D.lo>=5)]; fig,ax=plt.subplots(1,2,figsize=(9.6,4))
for c,col,n in (('par',PC,'parasitic'),('ded',DC,'dedicated')): d=D[D.cls==c]; t=(d.lo+d.hi)/2; ax[0].errorbar(t,d.eff,d.e_eff.abs(),fmt='o',ms=4,lw=1,color=col,label=n); ax[1].plot(t,d.sig,'o-',ms=4,lw=1,color=col,label=f'{n}: triggers of D'); ax[1].plot(t,d.bg,'s:',ms=4,lw=1,color=col,label=f'{n}: background')
ax[0].axhline(1,color='.4',lw=1); ax[0].set(xlabel='time since the flash [ms]',ylabel='D, x view alone: efficiency relative to late',ylim=(-.2,1.25)); ax[1].set(xlabel='time since the flash [ms]',ylabel='share of triggers with an x track on the band'); ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig('fig_d_xview.png',dpi=140)
