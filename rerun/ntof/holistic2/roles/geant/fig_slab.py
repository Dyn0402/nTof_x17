"""fig_slab.py -- pixe/slab.csv, slab_gas.csv -> fig_pixe_slab.png"""
import pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt,numpy as np
d=pd.read_csv('pixe/slab.csv'); g=pd.read_csv('pixe/slab_gas.csv'); d=d[~((d.material=='ArIso')&(d.E_MeV==6)&(d['mode']!='off'))]; d=pd.concat([d,g])
N={'G4_Cu':'Cu','G4_STAINLESS-STEEL':'steel','G4_Al':'Al','ArIso':'Ar gas'}; d['lab']=[f"{N[m]} {t*1000:g} µm\n{e:g} MeV" if t<1 else f"{N[m]} {t:g} mm\n{e:g} MeV" for m,t,e in zip(d.material,d.mm,d.E_MeV)]
L=list(dict.fromkeys(d[d['mode']=='k'].lab)); f,a=plt.subplots(2,1,figsize=(9,6),sharex=True,height_ratios=[3,2])
for m,c,o,n in(('k','C0',-.1,'--pixe k (this work)'),('full','C1',.1,'--pixe full (Geant4)'),('off','.5',0,'off')):
    q=d[d['mode']==m].set_index('lab').reindex(L); x=np.arange(len(L))+o
    if m!='off': a[0].errorbar(x,q.ratio,q.err,fmt='o',color=c,label=n); base=d[d['mode']=='off'].set_index('lab').reindex(L); a[1].plot(x,(q.cpu_s/q.n)/(base.cpu_s/base.n),'o',color=c)
a[0].axhline(1,color='k',lw=.8); a[0].set_ylabel('K photons made /\nliterature (σ$_K$ ω$_K$ n L)'); a[0].legend(frameon=False); a[1].set_yscale('log'); a[1].axhline(1,color='k',lw=.8); a[1].set_ylabel('CPU / no PIXE'); a[1].set_xticks(range(len(L)),L,fontsize=8); f.tight_layout(); f.savefig('fig_pixe_slab.png',dpi=130)
