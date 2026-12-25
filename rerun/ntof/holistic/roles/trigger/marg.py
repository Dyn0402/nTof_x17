import numpy as np,sys
from busy import *
def rel(D,s0,s1,M,P):
    """for each accepted trigger the time at which the 2nd slot frees (ns, absolute key)"""
    st=np.zeros(len(D)); b=D//1e9; F=np.zeros(len(D)); s=0
    for i in range(len(D)):
        if i==0 or b[i]!=b[i-1]: s=i
        x=D[i]+s0*1e3
        if i>s: x=max(x,st[i-1]+s1*1e3)
        if i-M>=s: x=max(x,st[i-M]+P*1e3)
        st[i]=x; F[i]=(st[i-1]+s1*1e3) if i>s else 0
    return F
if __name__=='__main__':
    for n in sys.argv[1:]:
        k,D,a=load(n)
        for p in ((12,198,4,1170),(10,197,4,1170),(8.5,197,4,1172)):
            F=rel(D,*p); j=np.searchsorted(D,k-500)-1; ok=(j>=0)&(D[j]//1e9==k//1e9); m=(k-F[np.maximum(j,0)])/1e3; t=(k%1e9)/1e6
            for lo,hi in ((1.01,3),(3,6),(6,12),(12,25)):
                e=np.r_[-60,-20,-10,-5,-2,0,2,5,10,20,40,80,200,1000]; print(p,lo,hi,[(int(x),round(a[q].mean(),2),int(q.sum())) for x,y in zip(e[:-1],e[1:]) for q in [ok&(m>=x)&(m<y)&(t>=lo)&(t<hi)] if q.sum()])
