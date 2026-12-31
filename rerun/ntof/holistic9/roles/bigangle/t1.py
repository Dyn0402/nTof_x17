"""t1.py -- Geant4: true slope of the second track in neighbour pairs when no slope cut is imposed (capsule 12B, turned sample r2 and full runs)."""
import glob,sys,os,pandas as pd,numpy as np
P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; os.chdir(P2); sys.path.insert(0,P2); src=open('simlib.py').read(); ns={}; exec(src.replace("(t.tu.abs()<.5)&(t.tv.abs()<.5)","(t.tu.abs()<20)"),ns); H=ns['H']
N6='/media/ucla/work/ntof_pass2/holistic6/neigh/sim/'; X3=__import__('re').search(r"X3\s*=\s*(.*)",open('model3.py').read()); print(X3.group(0)[:200] if X3 else '')
S={'r2':sorted(f[:-6] for f in glob.glob(N6+'r2_*_n.txt')),'full':ns['runs']('b12_*')+sorted(f[:-6] for f in glob.glob(N6+'n12_*_n.txt'))}
for n,b in S.items():
    d,N=ns['read'](b); x=d[d.tr&d.trk&(d.tu.abs()<.5)&(d.tv.abs()<.5)]; y=d[d.trk&d.wall]; j=x.merge(y,on='id',suffixes=('1','2')); j=j[(j.arm1!=j.arm2)&~((j.arm1+j.arm2==1)|(j.arm1+j.arm2==5))]; j['h']=np.where(j.tr2,.5,1.); m=j[['tu2','tv2']].abs().max(axis=1); L=np.array(list('DBAC')); j['lab']=L[j.arm1]+'>'+L[j.arm2]
    print(n,'%.2g'%N,len(j)); print(j.assign(b=pd.cut(m,[0,.5,.75,1,1.5,2.5,20])).groupby(['lab','b'],observed=False).h.sum().unstack().round(0).to_string()); j.to_parquet(f'/media/ucla/work/ntof_pass2/holistic9/bigangle/j_{n}.parquet')
