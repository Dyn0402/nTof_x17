"""spots.py -- places in each chamber where the median track charge is more than 2 x the chamber's median: size, rate, charge spectrum, scintillator confirmation, pointing, and history per run."""
import numpy as np,pandas as pd
from scipy import ndimage as N
M=np.load('cache/t2_maps.npz'); out=[]
for a in 'ACDB':
    n,q=M[f'{a}_late_n'],M[f'{a}_late_q_total']; med=np.nanmedian(np.where(n>=50,q,np.nan)); lab,k=N.label((n>=20)&(q>2*med))
    d=pd.read_parquet(f'cache/trk_{a}.parquet',columns=['run','h','ms','x_local','y_local','q_total','x_q_sum','y_q_sum','x_n_strips','y_n_strips','chi2dof_y','dca_source_mm','wall_'+a,'coinc_'+a,'coinc_'+{'A':'C','C':'A','B':'D','D':'B'}[a]],filters=[('gated','==',True),('cosmic','==',False),('ms','>=',25)])
    i=np.clip(((d.x_local+200)//5).astype(int),0,79); j=np.clip(((d.y_local+200)//5).astype(int),0,79); d['s']=lab[i,j]
    b=d[d.s==0]; print(f'{a}: median {med:.0f}, late tracks {len(d)}; outside spots q quantiles 1,16,50,84,99:',b.q_total.quantile([.01,.16,.5,.84,.99]).round(0).tolist(),'wall %.3f coinc %.3f dca50 %.1f'%(b['wall_'+a].mean(),b['coinc_'+a].mean(),b.dca_source_mm.median()))
    for s in range(1,k+1):
        g=d[d.s==s]
        if len(g)<300: continue
        r=g.groupby('run').q_total.median(); print(f'  spot {s}: cells {(lab==s).sum()} centre ({g.x_local.median():.0f},{g.y_local.median():.0f}) n {len(g)} q',g.q_total.quantile([.01,.16,.5,.84,.99]).round(0).tolist(),'wall %.3f coinc %.3f dca50 %.1f strips %.0f/%.0f'%(g['wall_'+a].mean(),g['coinc_'+a].mean(),g.dca_source_mm.median(),g.x_n_strips.median(),g.y_n_strips.median())); 
        if len(g)>1500: print('     per run q50/1000:',' '.join(f'{x}:{v/1000:.0f}' for x,v in r.items()))
