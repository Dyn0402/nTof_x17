"""stackcmp.py -- scint_stack arms A, C, D, present (old export, stage3_vt) against r4 with the complete export: every efficiency table, matched row by row. -> stackcmp.csv"""
import pandas as pd,numpy as np,glob,os
O='/media/ucla/work/ntof_pass2/ana/scint_stack/ana/';N='/media/dylan/data/x17/holistic2/redo/ana_r4/scint_stack/ana/'; R=[]
for f in sorted(glob.glob(N+'*_[ACD].parquet')):
    b=os.path.basename(f); a,c=pd.read_parquet(O+b),pd.read_parquet(f); 
    if len(a)!=len(c): R.append(dict(table=b[:-10],arm=b[-9],rows=f'{len(a)}/{len(c)}')); continue
    for k in a.select_dtypes('number').columns:
        if k in('eff','eff_on','eff_or','frac','k') or k.startswith(('eff','frac','conf','both')):
            d=(c[k]-a[k]).replace([np.inf,-np.inf],np.nan); w=a['n'] if 'n' in a else pd.Series(1,index=a.index); m=(w>2000) if 'n' in a else w>0; m&=d.notna()
            if m.sum(): R.append(dict(table=b[:-10],arm=b[-9],col=k,rows=int(m.sum()),mean=np.average(d[m],weights=w[m]),max=d[m].abs().max(),rms=d[m].std()))
R=pd.DataFrame(R); print(R.round(5).to_string()); R.to_csv('stackcmp.csv',index=False)
