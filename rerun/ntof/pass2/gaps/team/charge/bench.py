"""D (and C) bench column shape against n_TOF shape at the same selection; long run, both halves"""
from cc import *
import pandas as pd
rng=np.random.default_rng(0)
from pathlib import Path
O=Path('/media/ucla/work/ntof_pass2/gaps/bench')
for f in sorted(O.glob('*/mx17_[67]/col.npz')):
    arm={'6':'C','7':'D'}[f.parent.name[-1]]; t=pd.read_parquet(f.parent/'bow_gate_table.parquet').reset_index(); z=np.load(f,allow_pickle=True); sh=Shape(arm,32)
    t=t[(t.n_tracks==1)&(t.Chi2X<4)&(t.Chi2Y<4)]; off=np.median((t.x_p0-t.ref_mesh_x)[t.x_ok&(t.x_p0>200)])
    for p in 'xy':
        q=pd.DataFrame(dict(acq_tag=z[p+'_tag'],event_id=z[p+'_eid'].astype(int),i=np.arange(len(z[p+'_eid'])),nsig=z[p+'_nsig'],ncl=z[p+'_ncl'],sat=z[p+'_sat']))
        m=t[t[p+'_ok']&t[p+'_quality_ok'].astype(bool)].merge(q,on=['acq_tag','event_id']); m=m[~m.sat.astype(bool)&(m.nsig>=5)&(m.ncl==1)]; x=199.29-(m.ref_mesh_x+off).to_numpy(); S=z[p+'_S'][m.i.to_numpy()].astype(float)
        for lab,k in (('x<0',x<0),('x>0',x>0)):
            if k.sum()<100 or (arm=='D' and p=='x' and lab=='x>0'): continue
            b=box(S[k],arm); g=sh.fit(med(S[k])); print(f'{f.parts[-3][:20]:20s} {arm}{p} {lab} n={k.sum():5d} t0={b[0]:4.0f} T={b[1]:5.0f} | k={g[2]:5.2f}/us s={g[3]:4.0f} Tfree={g[1]:4.0f} | colmax {np.median(S[k].max(1)):.0f}',flush=True)
