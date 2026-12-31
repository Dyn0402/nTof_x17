"""T2: second electrons leaving the capsule per 1e6 12B decays, by model (files run/c_*[0-9].ph) ; reference single scattering"""
import glob,numpy as np,pandas as pd,re
C='ev kind x y z ux uy uz ke'.split(); G='/media/ucla/work/ntof_pass2/holistic6/neigh/gen/'; R={}
def sel(f):
    d=pd.read_csv(f,sep=' ',names=C); e=d[d.kind>0].sort_values(['ev','ke'],ascending=[True,False]); e['r']=e.groupby('ev').cumcount(); e['lead']=e.groupby('ev').ke.transform('max'); q=e.drop_duplicates('ev').set_index('ev')[['ux','uy','uz']]; s=e[(e.r>0)&(e.uy.abs()<.8*np.hypot(e.ux,e.uz))&(e.lead>3.5)].copy(); L=q.loc[s.ev].to_numpy(); s['c']=(s[['ux','uy','uz']].to_numpy()*L).sum(1); return s
F={}
import os
for f in sorted(x for x in glob.glob('run/c_*[0-9].ph') if os.path.exists(x[:-3]+'.done')): m=re.match(r'run/c_(\w+?)_\d+\.ph',f)[1]; F.setdefault(m,[]).append((f,int(open(f[:-3]+'.done').read())))
F['sample']=[('/home/dylan/.claude/jobs/22d6414e/tmp/neigh/run/'+f's1_{i}.ph',1500000) for i in (1,2,3)]; B=[.3,.5,.7,1.,1.5,2.5,20]; O=[];H={}
for m,l in F.items():
    s=pd.concat([sel(f) for f,_ in l]); N=sum(n for _,n in l); h=np.histogram(s.ke,B)[0]; ab=s[s.ke.between(.5,2.5)]; O.append(dict(model=m,decays=N,n=int((s.ke>.3).sum()),all=(s.ke>.3).sum()/N*1e6,e=(s.ke>.3).sum()**.5/N*1e6,**{f'{a}-{b}':x/N*1e6 for a,b,x in zip(B[:-1],B[1:],h)},n5=int(s.ke.between(.5,2.5).sum()),side=(ab.c.abs()<.6).sum()/N*1e6,eside=(ab.c.abs()<.6).sum()**.5/N*1e6,back=(ab.c<-.6).sum()/N*1e6,cos=ab.c.mean()))
O=pd.DataFrame(O); r=O[O.model=='ss']; r=r.iloc[0] if len(r) else O.iloc[-1]; O['ratio']=O['all']/r['all']; O['er']=O.ratio*np.hypot(O.n**-.5,r.n**-.5); O['ratio_side']=O.side/r.side; O['er_side']=O.ratio_side*np.hypot(O.eside/O.side,r.eside/r.side); print(O.round(3).T.to_string()); O.to_csv('prod.csv',index=False)
