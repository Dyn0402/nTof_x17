"""need.py -- fibre mass (g, 1.55 g/cm3) at which measured / predicted = 1 for three ways of adding fibre, at the outside shares .15, .205, .26 (measured decays 747, 699, 652 for the drawn capsule). Medians of final12 fix the small correction (cover, sampling). -> need.csv"""
import os; os.environ.update(M0='699.4',EM='.094',SH='.205',DSH='-.055')
import final12 as f12,fibre_fn as ff,numpy as np,pandas as pd; from prof12 import *
F=pd.read_csv('final_span.csv'); F=F[~F.pores_or_resin&F.cross_section.str.contains('TALYS')].set_index('case').ratio; R=[]
fam={'drawn liner, barrel only (A1)':('A1',lambda D:volume(f12.shape(1.,'doc',D),1.),np.arange(22.6,27,.1)),'drawn liner, everywhere (A2)':('A2',lambda D:volume(f12.shape(1.,'thick',D),1.),np.arange(22.6,27,.1)),'published liner, everywhere (B2)':('B2',lambda D:volume(f12.shape(PUBL,'thick',D),PUBL),np.arange(23.8,27.5,.1)),'drawn capsule, all parts times one factor':('C',lambda k:ff.VD*k,np.arange(.8,3.2,.02))}
for n,(c,v,g) in fam.items():
    V=[v(x) for x in g]; m=np.array([q.sum()*1.55 for q in V]); r=np.array([ff.ratio(q,699.4) for q in V]); r*=F[c]/np.interp(25.3 if c!='C' else 1,g,r)
    for M in(747.3,699.4,651.5): z=r*M/699.4; R.append(dict(family=n,decays=M,mass_g=np.interp(0,-(z-1)[::1],m) if z.min()<1<z.max() else np.nan,D_mm=np.interp(0,-(z-1),g) if z.min()<1<z.max() else np.nan,ratio_range=f'{z.max():.2f}-{z.min():.2f}'))
    s=np.log(F[c]); 
R=pd.DataFrame(R); R.to_csv('need.csv',index=False); print(R.round(2).to_string())
