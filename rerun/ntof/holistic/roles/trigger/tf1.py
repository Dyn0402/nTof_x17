"""tf1.py -- single-arm triggers: fraction with a track in the firing arm, against time since flash; per arm. -> tf1.csv"""
import glob,numpy as np,pandas as pd
E=np.r_[1,2,3,4,5,6,7,8,9,10,11,12,13,14,16,18,20,22,25,30,35,40,50,60,74]; nE=len(E)-1
fs=[f for f in sorted(glob.glob('mt/run_*.parquet')) if 'run_79_' not in f and 'run_81_' not in f]
H={}
def add(k,j): H[k]=H.get(k,0)+np.bincount(j,minlength=nE)
for f in fs:
    d=pd.read_parquet(f,columns=['t','fire','trk','trkq','trkw']); d={c:d[c].to_numpy().astype(float if c=='t' else int) for c in d}; j=np.digitize(d['t'],E)-1; ok=(j>=0)&(j<nE); d={c:v[ok] for c,v in d.items()}; j=j[ok]; F=d['fire']
    add('all',j); add('none',j[F==0]); add('multi',j[(F&(F-1))>0])
    for i,a in enumerate('ABCD'):
        m=F==(1<<i); add('n'+a,j[m]); add('oth'+a,j[m&((d['trk']&~(1<<i))>0)])
        for k in('trk','trkq','trkw'): add(k+a,j[m&((d[k]>>i)&1>0)])
o=pd.DataFrame(dict(lo=E[:-1],hi=E[1:],all=H['all'],none=H['none']/H['all'],multi=H['multi']/H['all']))
for a in 'ABCD':
    o['n'+a]=H['n'+a]
    for k in('trk','trkq','trkw','oth'): o[k+a]=H[k+a]/H['n'+a]
o.to_csv('tf1.csv',index=False); print(len(fs)); print(o.round(3).to_string())
