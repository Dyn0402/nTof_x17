"""Independent hand estimate: 3He absorptions per nominal pulse and radiative captures/IPC/X17 in the data set."""
import uproot,numpy as np
f=uproot.open('ear2_beam/data/Final_evaluated_flux_Phase4_EAR2.root'); print({k:v for k,v in f.classnames().items()})
for k in f.keys(cycle=False):
    o=f[k]
    try: v,e=o.to_numpy()[:2]
    except Exception:
        try: e,v=o.values()
        except Exception: continue
    print(k,getattr(o,'title',''),len(v),e[0],e[-1]); 
    if len(e)==len(v)+1:
        c=np.sqrt(e[1:]*e[:-1]); dl=np.log(e[1:]/e[:-1])
        for a,b in((1e-3,2.),(1e-3,1e3)):
            m=(c>a)&(c<b); print('  sum v',a,b,v[m].sum(),' sum v*dlnE',(v[m]*dl[m]).sum())
