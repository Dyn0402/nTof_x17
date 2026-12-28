"""figcap.py -> ../fig_capture.png"""
from spectra import *; import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; plt.rcParams.update({'font.size':9.5,'axes.edgecolor':'#888','axes.grid':True,'grid.color':'#e8e8e8','axes.axisbelow':True})
C=pd.read_csv('cmp.csv'); T=pd.read_csv('totals.csv'); F=pd.read_csv('factors.csv'); G=pd.read_csv('counts_G4.csv'); G=G[(G.kind=='cap')&(G.set=='w20')].set_index('Z')
el=['Al','Si','Cu','Fe','C','N','K','Ca','Cr','Mn','Na','Ni','B']; f,ax=plt.subplots(2,2,figsize=(11,7.4)); x=np.arange(len(el)); a=ax[0,0]
g=lambda s,c:np.array([C[(C.el==e)&(C.src==s)][c].iloc[0] if len(C[(C.el==e)&(C.src==s)]) else np.nan for e in el])
a.axhline(1,c='#888',lw=1); a.plot(x-.15,g('CapGam','ratio'),'ks',ms=5,label='CapGam (ENSDF)'); a.plot(x,g('G4 lxplus','ratio'),'o',c='#d1495b',label='Geant4 11.2.1 (production)'); a.plot(x+.15,g('G4 11.4.3','ratio'),'^',c='#2e86ab',label='Geant4 11.4.3'); a.set_xticks(x,el); a.set_ylim(.3,1.5); a.set_ylabel('mean photon energy per capture / Q'); a.legend(fontsize=8,loc='lower left'); a.set_title('Energy per capture',fontsize=10)
a=ax[0,1]; h=[natural(26,CG)[0],g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o112',26)[0],g4('/media/ucla/work/ntof_pass2/holistic3/xs/cap/spectra_g4/o114',26)[0]]; b=np.arange(0,11.1,.5)
for q,c,l in zip(h,('k','#d1495b','#2e86ab'),('CapGam','Geant4 11.2.1','Geant4 11.4.3')): a.stairs(np.histogram(mid,b,weights=q*mid)[0],b,color=c,label=l,lw=1.5)
a.set_xlabel('photon energy (MeV)'); a.set_ylabel('energy per capture in 0.5 MeV (MeV)'); a.set_title('Iron: photon energy per capture',fontsize=10); a.legend(fontsize=8)
a=ax[1,0]; F=F.set_index('el').loc[el]; a.axhline(1,c='#888',lw=1); a.bar(x-.2,F.F_soft,.38,color='#9ecae1',label='1.0-1.75 MeV'); a.bar(x+.2,F.F_hard,.38,color='#fdae6b',label='3-7 MeV'); a.set_xticks(x,[f'{e}\n{100*G.hard[Z]/G.hard.sum():.0f}%' if (Z:=next(k for k in SY if SY[k]==e)) in G.index else e for e in el]); a.set_ylabel('counts per capture, CapGam / Geant4 11.2.1'); a.set_title('Plastic counts by element (below: share of 3-7 MeV counts, 3He)',fontsize=10); a.legend(fontsize=8)
a=ax[1,1]; n=['no target','B4C','3He 2.0 mm']; er=dict(soft=[.04,.05,.03],hard=[.17,.26,.23])
for w,c,d in (('soft','#2e86ab',-.12),('hard','#e07b00',.12)):
    q=T[T.window==w].set_index('target').loc[n]; v=q[['corrected','scaledQ','endf','deep']]; a.errorbar(np.arange(3)+d,q.needed,er[w],fmt='o',c=c,label=('1.0-1.75' if w=='soft' else '3-7')+' MeV: data / Geant4'); a.errorbar(np.arange(3)+d+.07,q.corrected,[q.corrected-v.min(axis=1),v.max(axis=1)-q.corrected],fmt='s',mfc='w',c=c,label='  change from right photons')
a.axhline(1,c='#888',lw=1); a.set_xticks(range(3),n); a.set_ylim(.7,3.4); a.set_ylabel('factor on Geant4 counts'); a.legend(fontsize=8,loc='upper left',ncol=2); a.set_title('Needed factor and the factor from the photons',fontsize=10)
f.tight_layout(); f.savefig('../fig_capture.png',dpi=140)
