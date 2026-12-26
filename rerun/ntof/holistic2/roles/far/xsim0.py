"""xsim0.py -- preliminary: crossing classes per 1e5 decays from acscat's aimed electrons (A-C, wall / plastic / liquid of the entry arm; > 4 MeV; isotropic weights) and own-arm triggers per decay from calo's isotropic decays; least-squares mix to the A-C classes of xdata.csv (even), check on odd."""
import glob,re,numpy as np,pandas as pd
EE=dict(A=(.31,3.05),C=(.34,2.25)); g=np.random.default_rng(2); W={}
for k,p in (('wall','wa'),('plastic','pl'),('liquid','ls')):
    F=sorted(glob.glob(f'../../holistic/acscat/sim/{p}?.parquet')); q=pd.concat([pd.read_parquet(f,columns=['event','arm','wall_bar_eV','plas_bar_eV','vtx_z','wt','T']).assign(f=f) for f in F]); ng=sum(int(re.search(r'-n\s+(\d+)',open(f[:-8]+'.log').read()).group(1)) if re.search(r'-n\s+(\d+)',open(f[:-8]+'.log').read()) else 0 for f in F)
    q=q.drop_duplicates(['f','event','arm']); w=q.wall_bar_eV/1e6; pl=q.plas_bar_eV/1e6; q['w']=(w+g.normal(size=len(q))*.11*np.sqrt(w*.47)).clip(lower=0); q['p']=(pl+g.normal(size=len(q))*.12*np.sqrt(pl*3.455)).clip(lower=0); j=q[q.arm==2].merge(q[q.arm==3],on=['f','event'],suffixes=('A','C')); e=j.vtx_zA>0; r={}
    for ent,ex,m in (('A','C',e),('C','A',~e)):
        z=j[m&(j.wA>.24)&(j.wC>.24)]; te=(z['w'+ent]>EE[ent][0])&(z['p'+ent]>EE[ent][1]); tx=(z['w'+ex]>EE[ex][0])&(z['p'+ex]>EE[ex][1]); r[ent+'both']=(z.wtA*((te|tx)&(z.pA>.65)&(z.pC>.65))).sum(); r[ent+'exit_only']=(z.wtA*(tx&(z['p'+ent]<=.65))).sum(); r[ent+'entry_only']=(z.wtA*(te&(z['p'+ex]<=.65))).sum()
    W[k]=r; print(k,'files',len(F),'gen',ng,{a:round(b,2) for a,b in r.items()},'n',len(j))
W=pd.DataFrame(W); print((W/W.sum()).round(3))
X=pd.read_csv('xdata.csv'); 
for h in('even','odd'):
    x=X[(X.pair=='AC')&(X.half==h)&(X.ms=='40-74')].set_index('cls'); y=np.array([x.per1e5[c] for c in('both_01','exit1_only','entry0_only','both_10','exit0_only','entry1_only')]); er=np.array([x.e5[c] for c in('both_01','exit1_only','entry0_only','both_10','exit0_only','entry1_only')]); print(h,'data A->C both/exit-only/entry-only, C->A:',y.round(0),er.round(0))
print(W)
