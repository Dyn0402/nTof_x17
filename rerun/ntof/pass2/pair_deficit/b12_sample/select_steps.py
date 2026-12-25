"""select_steps.py -- 12B sample (1e7 decays, EOS b12_cfrp_ear2_g3163d6b_m2): choose the tracked triggered arms to digitise and write their drift-gas steps.
Chambers A and C, each used as a copy for both (local coordinates are the same).  Trigger: the measured edges, wall 0.285 MeV and plastic 3.2 MeV, on the largest bar sums of the arm.
Strata as in team/physics/steps_b12.py: pair (>= 2 leptons with |tan| < 0.5, >= 20 mm), near (second lepton outside 0.5), lone.  All pairs, 1500 near, 4000 lone."""
import glob,json,os,sys,numpy as np,pandas as pd,pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor as PP
sys.path.insert(0,os.path.expanduser('~/PycharmProjects/nTof_x17')); from sept26_prelim_analysis import same_chamber_g4 as G
W=os.environ.get('WORK_DATA','/media/ucla/work')+'/ntof_pass2/g4lib2/'; COL=['event','arm','file','w_min','w_max','px0','py0','pz0','wall_bar_eV','plas_bar_eV']
def one(fp):
    L=pd.read_parquet(fp,columns=COL); return L[((L.w_max-L.w_min)>=20)]
def steps(a):
    fp,want=a; out=[]; f=pq.ParquetFile(fp)
    for i in range(f.num_row_groups):
        d=f.read_row_group(i).to_pandas(); d=d[d.time<1e8]; g=d.eventID.astype('int64')*4+d.armID; m=g.isin(want.index); d=d[m].assign(kind=want.reindex(g[m]).to_numpy()); out.append(d)
    return pd.concat(out)
if __name__=='__main__':
    F=sorted(glob.glob(W+'parts_b12/*.parquet')); print(len(F),'truth files')
    with PP(8) as p: L=pd.concat(p.map(one,F,chunksize=20),ignore_index=True)
    L['job']=L.file.astype(str); T=[]; Z=pd.concat([pd.read_parquet(f) for f in F[:20]],ignore_index=True)      # positions for the frame fit
    for arm in range(4):
        Ro,t,_=G.frame(Z,arm); q=L[L.arm==arm].copy(); d=np.c_[q.px0,q.py0,q.pz0]@Ro.T; q['inside']=(abs(d[:,0]/d[:,2])<.5)&(abs(d[:,1]/d[:,2])<.5); q['fired']=(q.wall_bar_eV>=.285e6)&(q.plas_bar_eV>=3.2e6)
        e=q.groupby(['job','event','arm']).agg(n=('inside','size'),k=('inside','sum'),f=('fired','any')).reset_index(); e=e[e.f&(e.k>=1)]; T.append(e)
    e=pd.concat(T); e['kind']=np.where(e.k>=2,'pair',np.where(e.n>=2,'near','lone'))
    for arm,a in enumerate('DBAC'):
        z=e[e.arm==arm]; n=len(z); k=(z.kind=='pair').sum(); print(a,'tracked triggered',n,'true second track %.3f +- %.3f %%'%(100*k/n,100*k**.5/n))
    st=e.kind.value_counts().to_dict(); print('strata, all arms',st); json.dump(st,open(W+'b12_digi/strata.json','w'))
    e=e[e.arm>=2]; R=np.random.default_rng(1224); sel=pd.concat([e[e.kind=='pair'],e[e.kind=='near'].sample(1500,random_state=1),e[e.kind=='lone'].sample(4000,random_state=2)]); print('digitise',sel.kind.value_counts().to_dict())
    jobs=[]
    for fp in sorted(glob.glob(W+'steps_b12/*.parquet')):
        j=os.path.basename(fp)[:-8]; z=sel[sel.job==j]; jobs.append((fp,pd.Series(z.kind.to_numpy(),index=(z.event.astype('int64')*4+z.arm).to_numpy())))
    with PP(3) as p: S=pd.concat(p.map(steps,jobs),ignore_index=True)
    got=S.groupby('kind').apply(lambda d:d.groupby(['file','eventID','armID']).ngroups).to_dict(); print('steps found for',got,'rows',len(S)); S.to_parquet(W+'b12_digi/steps.parquet',index=False)
