"""c_trig.py -- one row per beam pulse from the full trigger list (tables/triggers): protons, wall-clock time, recorded triggers in slices and per arm. -> cache/bunch.parquet"""
import glob,os,re,numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor as PP
T='/media/ucla/work/ntof_pass2/holistic2/tables/triggers/'; S=[('e',9,12),('m',12,25),('l',28,74)]
C=['run','subrun','tag','ntof_run','bunch','in_bunch','has_beam','intensity_e10','t_wall','t_since_flash_ns','is_flash','no_mm_hit','has_flags','trig_A','trig_B','trig_C','trig_D']
def go(f):
    t=pd.read_parquet(f,columns=C); t=t[t.in_bunch&t.has_beam&(t.intensity_e10>50)]
    if not len(t): return None
    ms=t.t_since_flash_ns.to_numpy(float)/1e6; fl=t.is_flash.to_numpy(bool); k=['ntof_run','bunch']; o=t.groupby(k).agg(run=('run','first'),subrun=('subrun','first'),I=('intensity_e10','first'),t0=('t_wall','min'))
    for n,a,b in S:
        m=(~fl)&(ms>=a)&(ms<b); q=t[m]; g=q.groupby(k); o['n_'+n]=g.size(); o['z_'+n]=g.no_mm_hit.sum(); o['f_'+n]=g.has_flags.sum()
        for r in 'ABCD': o[f'{r}_{n}']=g['trig_'+r].sum()
    m=(~fl)&(ms>=50)&(ms<74); o['n_ll']=t[m].groupby(k).size(); m=(~fl)&(ms>=26)&(ms<35); o['n_l0']=t[m].groupby(k).size()
    z=[c for c in o if c not in("run","subrun","I","t0")]; o[z]=o[z].fillna(0); o["run"]=o.run.astype(str); o["subrun"]=o.subrun.astype(str); return o.reset_index()
if __name__=='__main__':
    F=sorted(glob.glob(T+'*.parquet'))
    with PP(2) as p: R=[r for r in p.map(go,F,chunksize=4) if r is not None]
    R=pd.concat(R,ignore_index=True); R.to_parquet('cache/bunch.parquet'); print(R.shape,R.I.sum()*1e10,R[['n_e','n_m','n_l']].sum().to_dict()); print(R.head().T)
