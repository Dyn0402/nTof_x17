"""lx_seg.py OUT RUN... (on lxplus) as lx_wall.py for runs that exist only as unmerged segments; all four walls"""
import sys,os,glob,time,numpy as np,uproot
out=sys.argv[1]; B='/eos/experiment/ntof/processing/official/completed/'
def add(c,h): m=max(len(c),len(h)); return np.pad(c,(0,m-len(c)))+np.pad(h,(0,m-len(h)))
for r in sys.argv[2:]:
    o=f'{out}/w_{r}.npz'; t0=time.time()
    if os.path.exists(o): continue
    F=sorted(glob.glob(f'{B}{r}/**/run{r}_*.root',recursive=True)); C={d:np.zeros(1,int) for d in ('WALA','WALB','WALC','WALD')}; P=[]; bad=0
    for f in F:
        try:
            g=uproot.open('root://eospublic.cern.ch/'+f); P.append(g['PKUP'].arrays(['BunchNumber','PulseIntensity','psTime'],library='np'))
            for d in C:
                if d in g: C[d]=add(C[d],np.bincount(g[d]['BunchNumber'].array(library='np')))
        except Exception as e: bad+=1; err=repr(e)[:100]
    if not P: print(r,'no data',len(F),bad,flush=True); continue
    np.savez_compressed(o,segs=len(F),bad=bad,**C,**{'P_'+k:np.concatenate([p[k] for p in P]) for k in P[0]}); print(r,len(F),'bad',bad,{k:int(v.sum()) for k,v in C.items()},round(time.time()-t0),flush=True)
