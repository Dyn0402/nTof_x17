"""figs.py -- the six figures of FINDINGS.txt"""
from ll import *; import scint_cal as S, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10.5,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False}); C=['#1f6fb4','#d1571b','#2b8a5a','#8a4fa3','#555555','#b8860b']
G=np.linspace(.4,8,80); s1=pd.read_csv(H+'stage1.csv'); f,ax=plt.subplots(2,4,figsize=(13.5,8),sharex=True)
EE={'Cs 0.48':.45,'Y 0.70':.7,'Y 1.61':1.55,'H 1.99':1.95,'B12 3-5':4.,'B12 4-8':5.2}
early=dict(A1=(37.9,45.3,44.3),A2=(48.0,48.5,45.6),B1=(94,98,76),B2=(65.5,69.8,65.8),C1=(88.6,87.5,86.8),C2=(73.9,75.5,70.5),D1=(54.1,57.7,48.3),D2=(61,77,65.6))
MU=pd.read_csv('/media/dylan/data/x17/calorimetry/c1/mip_per_bar.csv'); MU=MU[MU['sample']=='cosmic'].assign(b=lambda d:d.ch.str[3:]).set_index('b')
for a,b in zip(ax.T.flat,BARS):
    m=S.plastic_mV(G,b)/G; e=S._err(G,b); a.fill_between(G,m*(1-e),m*(1+e),color=C[0],alpha=.2,lw=0); a.plot(G,m,color=C[0],label='one curve per bar')
    for i,(lab,ks) in enumerate((('sources (beam off)',('Cs 0.48','Y 0.70','Y 1.61')),('2.2 MeV captures',('H 1.99',)),('$^{12}$B',('B12 3-5',)))): q=s1[(s1.bar==b)&s1['sample'].isin(ks)]; a.errorbar([EE[k] for k in q['sample']],q.k,.015*q.k,fmt='osD'[i],color=C[i+1],ms=5,label=lab)
    if b in KMU: a.errorbar([3.45],[MU.mpv[b]/3.455],[MU.mpv[b]/3.455*.03],fmt='^',color=C[4],label='cosmic muons')
    a.plot([.311,1.99],early[b][:2],'x',color='#aa0000',ms=6,label='steepest-fall estimator'); a.set_title(b); a.set_ylim(.7*m[0],1.35*m[0])
ax[0,0].legend(fontsize=8); [a.set_xlabel('energy in the plastic [MeV]') for a in ax[1]]; [a.set_ylabel('mV per MeV') for a in ax[:,0]]; f.tight_layout(); f.savefig(H+'fig_curves.png',dpi=130); plt.close(f)
f,ax=plt.subplots(2,4,figsize=(13.5,8))
for r,b in enumerate(('A2','C2')):
    J=pd.read_csv(H+'joint_r_even.csv').set_index('bar'); z=np.load(H+f'red/pull_r_even_{b}.npz')
    for a,(s,t) in zip(ax[r],(('cs','Cs-137, beam off'),('y','Y-88, beam off'),('h','single gammas, 3-20 ms'),('b12',r'wall and plastic, > 40 ms'))):
        e,y,v,m=[z[f'{s}_{q}'] for q in range(4)]; w=np.diff(e); x=.5*(e[1:]+e[:-1]); g=y>0; a.errorbar(x[g],(y/w)[g],(v/w)[g],fmt='.',ms=4,color=C[4],label='data (even runs)'); a.step(x,m/w,where='mid',color=C[1],label='Geant4 with the curve'); a.set(yscale='log',title=f'{b}: {t}',xlabel='amplitude [mV]',ylabel='counts per mV'); lo=(y/w)[g].min(); a.set_ylim(max(lo*.5,(y/w).max()*1e-4))
ax[0,0].legend(fontsize=9); f.tight_layout(); f.savefig(H+'fig_spectra.png',dpi=130); plt.close(f)
W=pd.read_csv(H+'tables/wall.csv'); f,a=plt.subplots(figsize=(9,6)); x=np.arange(16)
for i,(k,l,m) in enumerate((('k478','478 keV step (B$_4$C run)','o'),('kg','single gammas of captures','s'),('k12B','$^{12}$B electrons','D'),('kmu','cosmic muons','^'))): a.errorbar(x+.15*(i-1.5),W[k]/W.k,fmt=m,yerr=.02,color=C[i+1],label=l,ms=5)
a.fill_between(x,1-W.err/W.k,1+W.err/W.k,step='mid',color=C[0],alpha=.2,label='adopted, 1 sigma'); a.axhline(1,color=C[0],lw=1); a.set_xticks(x,W.grp); a.set(ylabel='scale / adopted scale',xlabel='wall group',ylim=(.85,1.18)); a.legend(ncol=2,fontsize=9); f.tight_layout(); f.savefig(H+'fig_wall.png',dpi=130); plt.close(f)
f,ax=plt.subplots(1,2,figsize=(13,5.6),sharey=True)
for a,(p,lab) in zip(ax,(('r','beam offset (10, 4.5) mm'),('q6','beam offset (6, 0) mm'))):
    Q=pd.read_csv(H+f'closure_{p}.csv'); x=np.arange(8)
    for i,ec in enumerate((3.3,3.8,4.5)): q=Q[(Q.sel=='odd')&(Q.Ecut==ec)].set_index('bar').loc[BARS]; a.errorbar(x+.2*(i-1),q.decays,np.hypot(q.stat,q.scale),fmt='osD'[i],color=C[i],label=f'above {ec} MeV')
    q=Q[(Q.sel=='odd')&(Q.Ecut==3.3)].decays.mean(); a.axhline(q,color='#999999',lw=1,ls='--',label='one number for all bars'); a.set_xticks(x,BARS); a.set(title=lab,xlabel='plastic bar',ylim=(700,1800))
ax[0].set_ylabel('$^{12}$B decays per 7e12 protons needed (odd runs)'); ax[0].legend(ncol=2,fontsize=9); f.tight_layout(); f.savefig(H+'fig_closure.png',dpi=130); plt.close(f)
M=pd.read_csv(H+'mapbeta.csv'); Z=pd.read_csv(H+'lmap_summary_r.csv').set_index('bar'); g=pd.read_csv(H+'joint_r_even.csv').set_index('bar').g_src; f,ax=plt.subplots(1,2,figsize=(13,5.6)); a=ax[0]
x=np.arange(len(M)); a.errorbar(x,M.beta,M.err,fmt='o',color=C[4],label='cosmic muons, run_149'); a.axhspan(.77,.97,color=C[1],alpha=.2,lw=0,label='expected if the map is light'); a.axhline(0,color=C[0],lw=1,label='muons do not follow the map'); a.set_xticks(x,M.bar); a.set(ylabel='slope of ln(muon pulse) against ln(map)',xlabel='plastic bar',ylim=(-.8,1.4)); a.legend(fontsize=9,loc='upper left')
a=ax[1]; a.errorbar(100*(Z.centre-1),100*(g-1).loc[Z.index],xerr=100*Z.e_centre,yerr=2,fmt='o',color=C[4]); [a.annotate(b,(100*(Z.centre[b]-1),100*(g[b]-1)),xytext=(5,5),textcoords='offset points') for b in Z.index]; l=np.array([-10,-2]); a.plot(l,l,color=C[1],label='expected if the dip explains the offset'); a.set(xlabel='map value at the source position - 1 [%]',ylabel='source gain relative to the beam samples - 1 [%]'); a.legend(fontsize=9); f.tight_layout(); f.savefig(H+'fig_maps.png',dpi=130); plt.close(f)
B=pd.read_csv(H+'wp2/b12_spectra.csv'); F=pd.read_csv(H+'wp2/b12_scale_fits.csv'); f,ax=plt.subplots(2,4,figsize=(13.5,8))
for r,v in enumerate(('e_plas','e_wall')):
    for a,(arm,b) in zip(ax[r],(('A',1),('A',2),('C',1),('C',2))): q=B[(B['var']==v)&(B.arm==arm)&(B.bar==b)]; p=F[(F['var']==v)&(F.arm==arm)&(F.bar==b)].iloc[0]; x=.5*(q.lo+q.hi); m=x>p.lo; n=q.data[m].sum()/q.g4[m].sum(); a.errorbar(x,q.data,np.sqrt(q.data),fmt='.',color=C[4],label='tracks, >= 40 ms'); a.step(x,q.g4*n,where='mid',color=C[1],label='Geant4 $^{12}$B'); a.set(title=f'{arm}{b}: data / Geant4 scale {p.scale:.3f}',xlabel=('plastic' if r==0 else 'wall')+' energy [MeV]',xlim=(0,9) if r==0 else (0,2)); a.set_ylabel('events')
ax[0,0].legend(fontsize=9); f.tight_layout(); f.savefig(H+'fig_b12.png',dpi=130)
