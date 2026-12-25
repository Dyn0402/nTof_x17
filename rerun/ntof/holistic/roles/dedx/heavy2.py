"""Q4: non-pointing and heavy fraction, data against Geant4 captures; untriggered gap tracks in Geant4 (all full-gap leptons)."""
import pandas as pd,numpy as np,glob
from lever_sim import load
d=load('g4_lib_gap.parquet'); R=np.random.default_rng(0); d['h']=np.where(d.arm.isin([2,3]),d.gx0,d.gz0) if 'h' not in d else d.h
b=.95/212; d['r']=np.arctan(d.th+R.normal(0,.035,len(d)))-np.arctan(b*d.h+0); tr=(d.wall_bar_eV>.285e6)&(d.plas_bar_eV>3.2e6)
for a in range(4): d.loc[d.arm==a,'r']-=d.r[(d.arm==a)&tr].median()
d['sec']=np.sqrt(1+d.th**2+d.tv**2); ref=np.log((d.edep_eV/d.sec)[tr]).median(); d['x']=np.log(d.edep_eV/d.sec)-ref+R.normal(0,.13,len(d))
other=d.trig_arms.fillna(0).astype(int).gt(0)&~tr; ok=(d.th.abs()<.5)&(d.tv.abs()<.5)
for n,m in (('triggered arm',tr&ok),('no trigger in arm',~tr&ok)):
    x=d[m]; print(n,len(x),'pointing |h|<.15:',round((x.r.abs()<.15).mean(),3),'f3',round((x.x>np.log(3)).mean(),4),'f5',round((x.x>np.log(5)).mean(),4),'f10',round((x.x>np.log(10)).mean(),5),'ke med',round(x.ke0.median(),2)); print(x.groupby(x.cap.astype(str)).agg(n=('x','size'),pt=('r',lambda v:(v.abs()<.15).mean())).query('n>50').round(3).to_string()); print(x[x.x>np.log(5)].ke0.describe()[['25%','50%','75%']].round(3).to_dict() if (x.x>np.log(5)).any() else '')
b12=load('g4_b12_gap.parquet'); b12=b12.sample(400000,random_state=1); t2=(b12.wall_bar_eV>.285e6)&(b12.plas_bar_eV>3.2e6); b12['r']=np.arctan(b12.th+R.normal(0,.035,len(b12)))-np.arctan(b*b12.h); 
for a in range(4): b12.loc[b12.arm==a,'r']-=b12.r[(b12.arm==a)&t2].median()
print('12B triggered pointing',(b12.r[t2].abs()<.15).mean().round(3),'untriggered',(b12.r[~t2].abs()<.15).mean().round(3))
