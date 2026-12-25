"""s4_src.py -- Geant4 12B from three places (capsule CFRP: library; scintillators of arms A and C: g4/run3.sh) and muons, per tracked event of chamber A or C: far share, second electron in the same chamber, partner in the opposite chamber."""
from lib import *; import glob
from sept26_prelim_analysis import same_chamber_g4 as G
from s3_mu import effs,E
Q0=pd.concat([pd.read_parquet(f) for f in glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_b12/p000_b0*.parquet')]); FR={k:G.frame(Q0,k) for k in range(4)}
eff,p1,pn=effs()
def prep(L):
    out=[]; L=L[(L.w_max-L.w_min)>=20]
    for arm in range(4):
        Ro=FR[arm][0]; q=L[L.arm==arm].copy(); d=np.c_[q.px0,q.py0,q.pz0]@Ro.T; q['tu'],q['tv']=d[:,0]/d[:,2],d[:,1]/d[:,2]; q['um'],q['vm']=q.u0+q.tu*(35.1-q.w0),q.v0+q.tv*(35.1-q.w0); q['out']=d[:,2]>0; out.append(q)
    q=pd.concat(out); q['ins']=(q.tu.abs()<.5)&(q.tv.abs()<.5); q['f']=(q.wall_bar_eV>=.285e6)&(q.plas_bar_eV>=3.2e6); q['ev']=q.file.astype(str)+'_'+q.event.astype(str); q['trig']=q.groupby('ev').f.transform('any')
    # horizontal miss of the source axis in the global frame
    n=np.hypot(q.px0,q.pz0); q['miss']=abs(q.gx0*q.pz0-q.gz0*q.px0)/n; return q
def summ(lab,q,n):
    q=q[q.trig&q.ins&q.arm.isin([2,3])]; g=q.groupby(['ev','arm']); e=g.agg(k=('um','size'),miss=('miss','min'),out=('out','first'),u0=('um','min'),u1=('um','max'),v0=('vm','min'),v1=('vm','max')); N=len(e); two=e[e.k>=2]; sep=np.maximum(two.u1-two.u0,two.v1-two.v0); h=np.histogram(sep,E)[0]; ef=(eff['A']+eff['C'])/2; f=(h*ef).sum()/N/.88; far=e.miss>60; b=e.reset_index().groupby('ev').arm.nunique()
    th=h/N; r=dict(sample=lab,decays=n,tracked=N,tracked_per_1e4=1e4*N/n if n else np.nan,far60=100*far.mean(),inward=100*(~e.out).mean(),true_second=100*len(two)/N,err=100*len(two)**.5/N,folded=100*f,second_if_far=100*(e.k[far]>=2).mean() if far.any() else np.nan,opposite=100*(b==2).sum()/N); return r
def rd(pat): return pd.concat([pd.read_parquet(f).assign(file=os.path.basename(f)) for f in sorted(glob.glob(pat)) if not f.endswith("_w.parquet")])
if __name__=='__main__':
    R=[]; F=sorted(glob.glob('/media/ucla/work/ntof_pass2/g4lib2/parts_b12/*.parquet'))[:200]; R.append(summ('12B capsule CFRP (library, 2e6)',prep(pd.concat([pd.read_parquet(f).assign(file=os.path.basename(f)) for f in F])),2000000))
    for lab,p,n1 in (('12B plastic bars','g4/pl[1-9]*.parquet',50000),('12B liquid','g4/ls[1-9]*.parquet',60000),('12B wall','g4/wl*.parquet',60000),('muons A-C','g4/mu[1-9][0-9].parquet',2500)):
        fs=[f for f in glob.glob(p) if not f.endswith("_w.parquet")]
        if fs: R.append(summ(lab,prep(rd(p)),sum({'ls1.':60000,'ls2.':60000,'wl1.':60000,'wl11':50000,'wl12':50000,'wl13':50000}.get(os.path.basename(f)[:4],n1 if 'ls' not in f else (60000 if os.path.basename(f)[3]=='.' else 100000)) for f in fs)))
    R=pd.DataFrame(R); print(R.round(2).to_string()); R.to_csv('g4_sources.csv',index=False)
