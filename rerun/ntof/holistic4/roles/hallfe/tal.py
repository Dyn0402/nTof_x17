"""tal.py -- all absorptions (capture and n,x) by volume, element, time bin and beam-energy decade, per 7e12 p -> tal.parquet; summary of where the neutrons end -> absorb.csv"""
import pandas as pd,numpy as np,os,sys,glob
from concurrent.futures import ProcessPoolExecutor
R='/media/ucla/work/ntof_pass2/holistic3/room/'; sys.path.insert(0,R); from ana import npulse
def rd(a):
    fn,w,per,lo=a; d=pd.read_csv(fn,usecols=['kind','name','tag','mat','Z','A','tb','n']); d['w']=d.n*w; d['per']=per; d['lo']=lo; return d.drop(columns='n').groupby(['per','lo','kind','name','tag','mat','Z','A','tb'],as_index=False).w.sum()
if __name__=='__main__':
    L=[]
    for per,s,d in(('none','npn','nplate'),('B4C','b4n','b4n'),('3He','nph','nplate')):
        J=[l.split() for l in open(f'{R}condor/{d}.sub')]; J=[f for f in J if len(f)==8 and f[1].isdigit() and f[0].rsplit('_',2)[0]==s]; J=[f for f in J if os.path.exists(f'{R}eos/{d}/{f[0]}_tally.csv.gz')]
        tot={}; 
        for f in J: tot[f[3]]=tot.get(f[3],0)+int(f[1])
        L+=[(f'{R}eos/{d}/{f[0]}_tally.csv.gz',npulse(float(f[3]),float(f[4]))/tot[f[3]],per,float(f[3])) for f in J]
        print(per,len(J),{k:round(npulse(float(k),float({x[3]:x[4] for x in J}[k]))) for k in tot})
    O=None
    with ProcessPoolExecutor(2) as ex:
        B=[]
        for i,d in enumerate(ex.map(rd,L,chunksize=8)):
            B.append(d)
            if len(B)==80 or i==len(L)-1: O=pd.concat(([O] if O is not None else [])+B).groupby(['per','lo','kind','name','tag','mat','Z','A','tb'],as_index=False).w.sum(); B=[]
    O.to_parquet('tal.parquet')
