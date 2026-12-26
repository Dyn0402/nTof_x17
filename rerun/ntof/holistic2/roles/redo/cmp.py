"""cmp.py [lab] -- the numbers of rerun/ntof/pass2/before_after.py for the present pass 2 (ana, stage3_vt) and the r4 run (ana_r4). -> cmp.csv"""
import sys,os; sys.path.insert(0,os.environ['CODE']+'/rerun/ntof/pass2'); import before_after as B,pandas as pd,numpy as np; from pathlib import Path
RUN={'now':(Path('/media/ucla/work/ntof_pass2/ana'),'pass2'),'r4':(Path(os.environ['X17_PASS1_ANA']),'pass2r4')}; o={}
for k,(d,l) in RUN.items():
    for fn in B.STUDIES:
        try:
            for s,q,v,e in fn(d,l): o.setdefault((s,q),{})[k]=float(v); o[s,q]['err_'+k]=np.nan if e is None else float(e)
        except (FileNotFoundError,KeyError) as x: print(k,fn.__name__,type(x).__name__,str(x)[:120])
T=pd.DataFrame([dict(study=s,quantity=q,**v) for (s,q),v in o.items()]); T['change']=T.r4-T.now; T['rel_%']=100*T.change/T.now.abs(); T['n_sig']=T.change.abs()/T.err_r4; T.to_csv('cmp.csv',index=False)
if __name__=='__main__':
    pd.set_option('display.width',230,'display.max_rows',900,'display.max_colwidth',70)
    for s,g in T.groupby('study',sort=False):
        g=g.dropna(subset=['now','r4']); z=g[(g['rel_%'].abs()>.05)&(g.change.abs()>1e-6)]; print(f'== {s}: {len(g)} numbers, {len(g)-len(z)} equal within 0.05 %'); 
        if len(z): print(z[['quantity','now','r4','err_r4','rel_%','n_sig']].round(4).to_string(index=False))
