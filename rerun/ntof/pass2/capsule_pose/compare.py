"""compare.py -- does the measured capsule position change the predicted same-chamber pairs?  Per-lepton truth of the Geant4 samples with the capsule as drawn and as measured (MX17_Geant scripts/condor/ntof_pose).
Per sample: events with a track in a chamber (|tan| < 0.5, >= 20 mm, trigger on the bar sums), the fraction with a second track, and that fraction x the two-track efficiency at the true separation (pair_response of the
digitised libraries).  Captures: event weights of the enhanced runs.  Errors: bootstrap over events.  -> results.csv"""
import glob,json,sys
from concurrent.futures import ProcessPoolExecutor as PP
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[4])); from sept26_prelim_analysis import same_chamber_g4 as G
W=Path('/media/ucla/work/ntof_pass2'); S=W/'g4lib2'; HERE=Path(__file__).resolve().parent; E=np.array([0,24,40,80,400.]); WM=35.1
SAMP={'12B, drawn':'parts_b12','12B, measured':'parts_pose_b12_moved','captures, drawn (library)':'parts_lib','captures, drawn (x20)':'parts_pose_cap_drawn','captures, measured (x20)':'parts_pose_cap_moved'}
EDGE={'0.5 MIP':(.2376e6,1.675e6),'measured edges':(.285e6,3.2e6)}
C=['event','file','arm','w_min','w_max','u0','v0','w0','gx0','gy0','gz0','px0','py0','pz0','wall_bar_eV','plas_bar_eV','weight','cap']
def eff():
    Z=pd.concat([pd.read_parquet(W/f'g4_sim/pair_response/g4_{a}_ear2_{x}_pass2_pairs.parquet') for a in 'AC' for x in ('he055e49','g3163d6b')]); Z=Z[Z.kind.str.startswith('true')]; return np.histogram(Z.dmax[Z.found_both.astype(bool)],E)[0]/np.histogram(Z.dmax,E)[0]
def rd(f):
    import pyarrow.parquet as pq; n=pq.ParquetFile(f).schema.names; d=pd.read_parquet(f,columns=[c for c in C if c in n]); d=d[d.w_max-d.w_min>=20]; d['file']=Path(f).stem if 'b12' in f else d.file; return d.assign(weight=d.weight if 'weight' in d else 1.)
def one(a):
    lab,sub=a; F=sorted(glob.glob(str(S/sub/'*.parquet'))); out=[]
    if not F: return out
    L=pd.concat(map(rd,F),ignore_index=True); Q=[]
    for k in range(4):
        R,t,_=G.frame(L,k); q=L[L.arm==k].copy(); d=np.c_[q.px0,q.py0,q.pz0]@R.T; q['tu'],q['tv']=d[:,0]/d[:,2],d[:,1]/d[:,2]; q=q[(q.tu.abs()<.5)&(q.tv.abs()<.5)]; q['um'],q['vm']=q.u0+q.tu*(WM-q.w0),q.v0+q.tv*(WM-q.w0); Q.append(q)
    Q=pd.concat(Q); ef=eff(); rng=np.random.default_rng(1)
    for el,(w,p) in EDGE.items():
        g=Q[(Q.wall_bar_eV>=w)&(Q.plas_bar_eV>=p)].groupby(['file','event','arm']); x=g.agg(n=('um','size'),wt=('weight','first'),cap=('cap','first'),u0=('um','min'),u1=('um','max'),v0=('vm','min'),v1=('vm','max')).reset_index(); sep=np.maximum(x.u1-x.u0,x.v1-x.v0).to_numpy(); two=(x.n>=2).to_numpy(); wt=x.wt.to_numpy(float); e=np.where(two,ef[np.clip(np.digitize(sep,E)-1,0,3)],0)
        for sel,m in (('all',np.ones(len(x),bool)),('A+C',x.arm.to_numpy()>=2),('capsule Al, all',(x.cap=='ncapture_wall_al').to_numpy())):
            if not m.any(): continue
            W0,T,F2=wt[m],two[m],e[m]; f=lambda i:(100*(W0[i]*T[i]).sum()/W0[i].sum(),100*(W0[i]*F2[i]).sum()/W0[i].sum()); c=f(np.arange(len(W0))); b=np.array([f(rng.integers(0,len(W0),len(W0))) for _ in range(100)])
            out.append(dict(sample=lab,trigger=el,arms=sel,tracked=int(m.sum()),pairs=int(T.sum()),weighted=W0.sum(),true=c[0],true_err=b[:,0].std(),folded=c[1],folded_err=b[:,1].std(),below24=100*(W0*(T&(sep[m]<24))).sum()/max((W0*T).sum(),1e-9)))
    return out
if __name__=='__main__':
    with PP(3) as p: R=pd.DataFrame(sum(p.map(one,SAMP.items()),[]))
    R.to_csv(HERE/'results.csv',index=False); pd.set_option('display.width',220); print(R.round(3).to_string())
    for a,b in (('12B, measured','12B, drawn'),('captures, measured (x20)','captures, drawn (x20)'),('captures, drawn (x20)','captures, drawn (library)')):
        for el,ar in ((x,y) for x in EDGE for y in ('all','capsule Al, all')):
            z=R[(R.trigger==el)&(R.arms==ar)].set_index('sample')
            if a in z.index and b in z.index:
                for c in ('true','folded'): r=z[c][a]/z[c][b]; print(f'{a} / {b}, {ar}, {el}, {c}: {r:.2f} +- {r*np.hypot(z[c+"_err"][a]/z[c][a],z[c+"_err"][b]/z[c][b]):.2f}')
    # captures in the capsule's Al have equal weights inside each sample: plain counts, the two drawn samples together
    for el in EDGE:
        z=R[(R.trigger==el)&(R.arms=='capsule Al, all')].set_index('sample'); d=z.loc[[s for s in z.index if 'drawn' in s],['tracked','pairs']].sum(); m=z.loc['captures, measured (x20)']; a,b=m.pairs/m.tracked,d.pairs/d.tracked
        print(f'capsule Al, counts, {el}: measured {m.pairs}/{m.tracked} = {100*a:.2f} %, drawn {d.pairs}/{d.tracked} = {100*b:.2f} %, ratio {a/b:.2f} +- {a/b*(1/m.pairs+1/d.pairs)**.5:.2f}')
