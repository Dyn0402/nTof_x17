"""pause2.py -- which nuclides: non-negative sums of known half-lives, both pauses, energy bands together (each nuclide has a free amplitude per band and pause) -> pause2.csv"""
from pause import *; from scipy.optimize import nnls; import itertools,pandas as pd
T={'27Mg':9.44,'11C':20.36,'128I':25.0,'38Cl':37.2,'116mIn':54.3,'41Ar':109.6,'56Mn':154.7,'24Na':898.,'66Cu':5.12,'28Al':2.245}
B=[('w .11-.3',0,slice(0,3)),('w .3-.7',0,slice(3,6)),('w .7-1',0,slice(6,7)),('w 1-1.5',0,slice(7,8)),('w 1.5-3',0,slice(8,9)),('p .6-1',1,slice(0,2)),('p 1-1.6',1,slice(2,4)),('p 1.6-2.5',1,slice(4,6)),('p 2.5-4.5',1,slice(6,9))]
def cut(nm,arms=slice(None)): t,SP,SW=load(nm); return [bins(t,(SW,SP)[k][:,arms,s].sum((1,2)).astype(float)) for _,k,s in B]
def go(D,names):
    c=0; am=[]
    for a,r,e in D: A=np.c_[np.ones(len(a)),*[2**(-(a-60)/T[n]) for n in names]]; x,rn=nnls(A/e[:,None],r/e); c+=rn**2; am.append(x[1:])
    return c,np.array(am)
if __name__=='__main__':
    D={n:cut(n) for n in SET}; nd={n:sum(len(a[0]) for a in D[n]) for n in SET}; rows=[]
    for n in SET:
        for k in(1,2,3,4):
            R=sorted(((go(D[n],c)[0],c) for c in itertools.combinations(T,k)),key=lambda x:x[0])[:6]; print(n,k,'nuclides, points',nd[n],[(round(c),'+'.join(s)) for c,s in R]); rows+=[dict(pause=n,k=k,chi2=c,set='+'.join(s)) for c,s in R]
    for s in(('27Mg','38Cl','56Mn'),('27Mg','116mIn','56Mn'),('27Mg','11C','56Mn'),('27Mg','11C','116mIn','56Mn'),('27Mg','11C','38Cl','56Mn')):
        for n in SET:
            c,a=go(D[n],s); print(n,'+'.join(s),f'chi2 {c:.0f}/{nd[n]-9*(1+len(s))}'); 
            if n=='6 Aug': print(pd.DataFrame(a.round(1),index=[b[0] for b in B],columns=s).T.to_string())
    pd.DataFrame(rows).to_csv('pause2.csv',index=False)
