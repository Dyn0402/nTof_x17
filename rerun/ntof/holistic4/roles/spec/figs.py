import closure as C; from closure import *; import rfit as F; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.25,'legend.frameon':False}); c1,c2,cg='#1f6fb4','#c8552b','#888888'
# 1 yield against the cut and spectrum ratio
Z=pd.read_csv('yield_cut.csv',index_col=0); r=pd.read_csv('spectrum_ratio.csv'); fig,ax=plt.subplots(1,2,figsize=(11,4))
x=Z.index.to_numpy(float); ax[0].fill_between(x,Z.ratio-Z.err,Z.ratio+Z.err,color=c1,alpha=.18,lw=0,label='systematic + counting'); ax[0].plot(x,Z.ratio,'o-',color=c1,label='new response'); ax[0].plot(x,Z.old,'s--',color=c2,label='old tables'); ax[0].axhline(1,color=cg,lw=1); ax[0].set(xlabel='energy cut in the plastic [MeV]',ylabel='$^{12}$B decays / decays at the hardware edge',ylim=(.4,1.25)); ax[0].legend(loc='lower left')
e=np.array([3.65,4.25,4.75,5.25,5.75,6.25,6.75,7.5,9.]); ax[1].fill_between(e,r.ratio-r.syst,r.ratio+r.syst,color=c1,alpha=.18,lw=0); ax[1].errorbar(e,r.ratio,r.stat,fmt='o',color=c1,label='new response'); ax[1].plot(e,r.old,'s--',color=c2,label='old tables'); ax[1].axhline(1,color=cg,lw=1); ax[1].set(xlabel='energy in the leading plastic bar [MeV]',ylabel='data / Geant4',ylim=(.4,1.25)); ax[1].legend(loc='lower left'); fig.tight_layout(); fig.savefig('fig_yield_cut.png',dpi=140); plt.close()
# 2 cosmics
q=pd.read_csv('cosq.csv'); fig,ax=plt.subplots(figsize=(7,4.7)); mk='osD^vP*X'; co=[cg,cg,'#c8552b','#e0a030','#1f6fb4','#6fa8dc','#2e8b57','#8fbc5a']
for i,b in enumerate(BARS): g=q[q.bar==b]; ax.errorbar(g.E_ref,g.ratio,g.err,fmt=mk[i]+'-',color=co[i],ms=5,lw=1,label=b)
ax.axhline(1,color=cg,lw=1); ax.set(xlabel='energy at the same quantile in A1+A2 [MeV]',ylabel='pulse height / that of A1+A2 (straight line through 4 MeV)'); ax.legend(ncol=4); fig.tight_layout(); fig.savefig('fig_cosmics.png',dpi=140); plt.close()
# 3 curves with the sources
K=pd.read_csv('resp_2_K.csv').set_index('bar'); K9=pd.read_csv('resp_9_K.csv').set_index('bar'); st=pd.read_csv('/media/ucla/work/ntof_pass2/holistic2/escale/stage1.csv'); L=np.linspace(.3,10,200); fig,ax=plt.subplots(2,4,figsize=(13,6),sharex=True)
for i,b in enumerate(BARS):
    A=ax.flat[i]; r=K.loc[b]; n=K9.loc[b]; A.plot(L,NEW.k[b]/(1+NEW.c[b]*L),'--',color=c2,label='old table'); A.plot(L,F.f(L,(r.k,r.c,r.L0),'K')/L,color=c1,label='new: tracks + cosmics'); A.plot(L,F.f(L,(n.k,n.c,n.L0),'K')/L,':',color='k',label='without $^{12}$B'); s=st[(st.bar==b)&st['sample'].isin(['Cs 0.48','Y 0.70','Y 1.61','H 1.99'])]; A.plot(s.E,s.k,'o',color='k',ms=4,label='gamma lines'); A.set_title(b,loc='left'); m=s.k.mean(); A.set_ylim(.6*m,1.15*m)
for A in ax[1]: A.set_xlabel('light [MeV]')
for A in ax[:,0]: A.set_ylabel('mV per MeV')
ax[0,0].legend(fontsize=8,loc='lower left'); fig.tight_layout(); fig.savefig('fig_curves.png',dpi=140); plt.close()
# 4 spectra per bar
N,e,Na,bd,o2,fs=run(New(2,'K'),None); B=pd.read_csv('bands.csv'); fig,ax=plt.subplots(2,4,figsize=(13,6),sharex=True,sharey=True); m=.5*(EB[1:]+EB[:-1])
for i,b in enumerate(BARS):
    A=ax.flat[i]
    for v,c,mk_ in(('old tables',c2,'s'),('new K',c1,'o')): g=B[(B.v==v)&(B.bar==b)]; A.errorbar(m,g.r,g.er,fmt=mk_,color=c,ms=4,label={'old tables':'old tables','new K':'new response'}[v])
    A.axhline(1,color=cg,lw=1); A.set_title(b,loc='left'); A.set_ylim(-.2,1.7)
for A in ax[1]: A.set_xlabel('energy [MeV]')
for A in ax[:,0]: A.set_ylabel('data / Geant4 (3.3-5 MeV = 1)')
ax[0,0].legend(fontsize=8,loc='lower left'); fig.tight_layout(); fig.savefig('fig_bars.png',dpi=140); plt.close()
# 5 walls
W=pd.read_csv('wallfit.csv').groupby('grp').mean(numeric_only=True); fig,ax=plt.subplots(1,2,figsize=(11,4)); x=np.arange(len(W)); ax[0].plot(x,W.scale,'o',color=c1); ax[0].axhline(1,color=cg,lw=1); ax[0].set(ylabel='wall energy data / Geant4',ylim=(.8,1.12)); ax[1].plot(x,100*W.w500_table,'s',color=c2,label='tables'); ax[1].plot(x,100*W.w500,'o',color=c1,label='fit to late tracks'); ax[1].set(ylabel='width at 0.5 MeV [%]',ylim=(0,22)); ax[1].legend()
for A in ax: A.set_xticks(x,W.index)
fig.tight_layout(); fig.savefig('fig_wall.png',dpi=140)
