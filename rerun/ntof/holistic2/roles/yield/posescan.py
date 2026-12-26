"""posescan.py -- the pose fit of capsule_b12_fit.py (tracks of A, C, D, 33 points, 0.7 mm systematic) on a wider grid of beam offsets, two starts each. -> posescan.csv"""
import sys,time; sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
import numpy as np,pandas as pd
from sept26_prelim_analysis import capsule_b12_fit as F
from concurrent.futures import ProcessPoolExecutor as PP
def go(b): t=time.time(); r=F.fit4((b,F.YC,1)); r['sec']=time.time()-t; return r
if __name__=='__main__':
    J=[(6,0),(12,6)] if len(sys.argv)>1 else [(x,z) for x in(4,6,8,10,12,14,16) for z in(-3,0,3,6,9)]
    with PP(2) as p: R=pd.DataFrame(p.map(go,J))
    if len(sys.argv)==1: R.to_csv('posescan.csv',index=False)
    print(R.round(3).to_string())
