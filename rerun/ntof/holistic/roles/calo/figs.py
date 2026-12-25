import pickle; from topo import *; from q2a import cal,cosm; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#777','axes.linewidth':.8,'xtick.color':'#444','ytick.color':'#444','legend.frameon':False,'savefig.dpi':150})
C1,C2,C3,C4='#2a6fbb','#d9742b','#3a9a6b','#888888'
# 1 12B plastic spectra, 8 bars
fig,ax=plt.subplots(2,4,figsize=(12,7),sharex=True,sharey=True); Rr=pd.read_csv('b12_response.csv')
for a in range(4):
    for b in(1,2):
        z=np.load(f'q1b_{ARM[a]}{b}.npy'); x=(z[0]+z[1])/2; wd=z[1]-z[0]; p=ax[b-1,a]; r=Rr[(Rr.arm==ARM[a])&(Rr.bar==b)].iloc[0]; p.errorbar(x,z[2]/wd,z[3]/wd,fmt='o',ms=3.5,color=C1,label='data ≥ 40 ms, cosmics removed'); p.fill_between(x,(z[4]-z[5])/wd,(z[4]+z[5])/wd,color=C2,alpha=.35); p.plot(x,z[4]/wd,color=C2,lw=1.3,label='¹²B Geant4 with fitted response'); p.plot(x,z[6]/wd,color=C4,lw=1,ls='--',label='cosmics (removed)'); p.set_yscale('log'); p.set_ylim(1,None); p.set_title(f'{ARM[a]}{b}   χ²/dof {r.chi2:.0f}/{int(r.ndf)}',fontsize=10.5)
for p in ax[1]: p.set_xlabel('plastic energy, muon scale [MeV]')
for p in ax[:,0]: p.set_ylabel('triggers per MeV')
ax[0,1].legend(fontsize=7.5,loc='lower left'); fig.tight_layout(); fig.savefig('fig_b12_spectrum.png'); plt.close()
# 2 time slices of the energy spectrum
e,T,Rf=pickle.load(open('et.pkl','rb')); fig,ax=plt.subplots(1,2,figsize=(11,4.6)); x=(e[1:]+e[:-1])/2; w=np.diff(e)
lb=[h for h in [simE('lib')[0]]][0]; lb=lb[lb.hw&(lb.P>=3.3)&(lb.Wm>=.32)]; hs=np.histogram(lb.P,e)[0]
for a,cc in zip('ABCD',(C1,C2,C3,'#8a5cb8')): r=Rf[a]; ax[0].errorbar(x,r['Cs']/w,r['sC']/w,fmt='o',ms=3.5,color=cc,label=f'arm {a}, non-¹²B part')
ax[0].fill_between(x,(hs-hs**.5)/hs.sum()/w,(hs+hs**.5)/hs.sum()/w,step='mid',color=C4,alpha=.4,label='Geant4 captures'); ax[0].axvline(7.72,color='#444',lw=.8,ls=':'); ax[0].text(7.8,.3,'7.72 MeV',fontsize=9); ax[0].set_yscale('log'); ax[0].set_ylim(1e-5,1); ax[0].set_xlim(3,12); ax[0].set_xlabel('plastic energy, ¹²B scale [MeV]'); ax[0].set_ylabel('share per MeV'); ax[0].legend(fontsize=8.5)
tm=(T[1:]+T[:-1])/2; dt=np.diff(T)
for a,cc in zip('ABCD',(C1,C2,C3,'#8a5cb8')): r=Rf[a]; ax[1].errorbar(tm,r['H'].sum(0)/dt/r['NP'],r['H'].sum(0)**.5/dt/r['NP'],fmt='o',ms=3.5,color=cc,label=f'arm {a}'); ax[1].plot(tm,r['Bs'].sum()*np.exp(-tm/29.14)/r['NP'],color=cc,lw=1)
ax[1].plot([],[],color=C4,lw=1,label='¹²B part, τ = 29.14 ms'); ax[1].plot(tm,Rf['A']['K'].sum(0)/dt/Rf['A']['NP'],color=C4,ls='--',lw=1,label='cosmics (A)'); ax[1].set_yscale('log'); ax[1].set_xlabel('time after the flash [ms]'); ax[1].set_ylabel('triggers per ms per 7×10¹² protons'); ax[1].legend(fontsize=8.5); fig.tight_layout(); fig.savefig('fig_energy_time.png'); plt.close()
# 3 wall tail
Q=pd.read_csv('q4b.csv'); fig,ax=plt.subplots(1,2,figsize=(11,4.6))
for k,(c,ec,lab) in enumerate((('w>.76','e_w','share with wall > 0.76 MeV (1.6 MIP)'),('ng2','e_ng2','share with ≥ 2 wall groups'))):
    p=ax[k]
    for a,cc in zip('ABCD',(C1,C2,C3,'#8a5cb8')): q=Q[(Q.arm==a)&Q.set.str.startswith('cap')]; p.errorbar([4,6.5,10,16],q[c],q[ec],fmt='o',ms=4.5,color=cc,label=f'arm {a}, early part'); l=Q[(Q.arm==a)&Q.set.str.startswith('late')].iloc[0]; p.errorbar([58+'ABCD'.index(a)*2-3],[l[c]],[l[ec]],fmt='s',ms=4.5,mfc='white',color=cc)
    for s,cc,tx,x0,x1 in(('lib capsule','#444','captures in capsule',2,22),('gtb',C2,'external γ, top/bottom',2,22),('gsd','#c23b3b','external γ, sides',2,22),('b12m',C4,'¹²B in capsule',42,76)): r=Q[Q.set==s].iloc[0]; p.fill_between([x0,x1],r[c]-r[ec],r[c]+r[ec],color=cc,alpha=.22,lw=0); p.plot([x0,x1],[r[c]]*2,color=cc,lw=1.2,label=f'Geant4 {tx}')
    p.set_xlabel('time after the flash [ms]  (squares: 40–76 ms, all late)'); p.set_ylabel(lab); p.set_ylim(0,(.55,.062)[k])
ax[1].legend(fontsize=7.5,loc='upper right',ncol=2); fig.tight_layout(); fig.savefig('fig_wall_tail.png'); plt.close()
# 4 energy vs scattering
q=pd.read_csv('q5.csv'); fig,ax=plt.subplots(figsize=(6.9,4.6))
for a,cc in(('A',C1),('C',C3)): z=q[q.arm==a]; x=(z.lo+z.hi)/2; ax.errorbar(x,z['mean']/z['mean'].iloc[0],z.e/z['mean'].iloc[0],fmt='o',ms=4.5,color=cc,label=f'chamber {a}, ≥ 25 ms'); ax.fill_between(x,(z.s_mean-z.s_e)/z.s_mean.iloc[0],(z.s_mean+z.s_e)/z.s_mean.iloc[0],color=cc,alpha=.22,label=f'¹²B Geant4, {a}')
ax.set_xlabel('|track tangent − tangent of the line from the source|'); ax.set_ylabel('mean plastic energy, relative to the first bin'); ax.legend(fontsize=9); fig.tight_layout(); fig.savefig('fig_energy_scatter.png'); plt.close()
