"""pool all cosmic column npz of A,C,D into one file per arm (all events, no cuts)"""
import numpy as np,pandas as pd
W='/media/ucla/work/ntof_pass1/'
vt=pd.read_parquet(W+'vt/vt_smooth.parquet')
for arm in 'DAC':
    v=vt[(vt.arm==arm)&(vt.trigger=='cosmic')];o={}
    for r in v.itertuples():
        try:z=np.load(W+f'vt_npz/run_{r.run}/{r.subrun}/vt_run_{r.run}_{r.subrun}_{r.tag}_{arm}.npz')
        except FileNotFoundError:continue
        n=len(z['eid'])
        if not n:continue
        for p in 'xy':
            for k in('cen','rms','nsig','ncl','sat','tan_pass','S','q','smax','t0','T'):o.setdefault(f'{p}_{k}',[]).append(z[f'{p}_{k}'])
        o.setdefault('eid',[]).append(z['eid']);o.setdefault('run',[]).append(np.full(n,r.run));o.setdefault('sub',[]).append(np.full(n,int(r.subrun[-4:])));o.setdefault('vfit',[]).append(np.full(n,r.v_fit));o.setdefault('tag',[]).append(np.full(n,r.tag))
    o={k:np.concatenate(x) for k,x in o.items()};np.savez(f'pool_{arm}.npz',**o);print(arm,len(o['eid']),np.unique(o['run']))
