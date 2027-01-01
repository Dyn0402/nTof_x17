"""dsrc.py <Z> <class> <seed> <N> -- complete measured cascades of element Z from the library points of one class (drawn with weight w), for the check M1"""
import sys,numpy as np,pandas as pd,lev; z,c,sd,N=int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); B='/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/coinc10/run/'; P=pd.read_parquet('points_3he.parquet'); P=P[P.cl==c]; r=np.random.default_rng(sd); i=r.choice(len(P),N,p=(P.w/P.w.sum()).to_numpy()); L=lev.cascades(z,20000,r); L=[l[l>.5] for l in L]; j=r.integers(0,len(L),N); X=P[['x','y','z','t']].to_numpy()[i]; n=0
with open(f'{B}src_d{z}_{c}_{sd}.bin','wb') as f:
    for a in range(N):
        e=L[j[a]]
        if len(e): f.write(np.r_[X[a],len(e),e].astype('<f4').tobytes()); n+=1
print('N',n,'of',N)
