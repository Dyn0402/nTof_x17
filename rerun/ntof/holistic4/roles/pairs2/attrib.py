"""attrib.py -- which change makes the tail longer: new sample with the old trigger (fixed 2.4 / 0.285 MeV) and the old spectrum limit (> 4 MeV), same smearing (Gauss 55 mrad), plastic births only in both -> prints"""
from tailtest import *; import tailtest as t
def rep(nm,j,w0):
    m=smear(j,'gauss',.055,names=None if 'new' in nm else 'AC'); w=w0[m.k]*m.w.to_numpy(); a=tailof(m,w,100,150); b=tailof(m,w,150,180); k=m.sb&(m.open>100)&(m.open<=150); e=np.sqrt((np.bincount(m.k[k],w[k])**2).sum()); print(f'{nm:50s} tail / (150-180) = {100*a/b:.2f} +- {100*e/b:.2f} %   pairs {len(j)}')
from cross import g4
o=g4('p[l]?.parquet').rename(columns={f'{q}{x}0{i}':f'{q}{x}{i}' for q in 'gp' for x in 'xyz' for i in '12'}); rep('old, plastic',o,o.wt1.to_numpy())
d,N=read(runs('pl_*')); j=twoarm(d); j=j[j.arm1.isin([2,3])&j.arm2.isin([2,3])].reset_index(drop=True); rep('new, plastic',j,(j.wt1*j.h).to_numpy()); k=(j.T1>4).to_numpy(); rep('new, T > 4 MeV',j[k].reset_index(drop=True),(j.wt1*j.h).to_numpy()[k])
d['tr']=(d.plas>2.4); j=twoarm(d); j=j[j.arm1.isin([2,3])&j.arm2.isin([2,3])&(j.T1>4)].reset_index(drop=True); rep('new, old trigger 2.4 MeV, T > 4 MeV',j,(j.wt1*j.h).to_numpy())
q=j.T1; print('energy of the crossing electrons at birth, new: quartiles',np.percentile(q,[5,25,50,75]).round(2)); print('old',np.percentile(o.T1,[5,25,50,75]).round(2))
