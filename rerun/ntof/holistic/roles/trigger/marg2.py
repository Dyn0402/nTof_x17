"""margin scan: accept fraction of strong candidates against time since the model says DREAM is free, by the constraint that sets the free time"""
import sys
from busy import *
import ctypes
def rel2(D,nbuf,s0=8.5,s1=197.,M=4,P=1172.):
    n=len(D); st=np.zeros(n); b=D//1e9; F=np.zeros(n); W=np.zeros(n,int); s=0
    for i in range(n):
        if i==0 or b[i]!=b[i-1]: s=i
        c=[D[i]+s0*1e3, st[i-1]+s1*1e3 if i>s else -1, st[i-M]+P*1e3 if i-M>=s else -1]; W[i]=int(np.argmax(c)); st[i]=max(c); j=i-nbuf+1; F[i]=st[j]+s1*1e3 if j>=s else 0; W[i]=W[j] if j>=s else 0
    return F,W
if __name__=='__main__':
    nbuf=int(sys.argv[1])
    for n in sys.argv[2:]:
        k,D,a=load(n); F,W=rel2(D,nbuf); j=np.searchsorted(D,k-500)-1; m=(k-F[j])/1e3; t=(k%1e9)/1e6; w=W[j]
        for lo,hi in ((1.01,3),(3,6),(6,12),(12,25),(25,74)):
            for c in (0,1,2):
                e=np.r_[-60,-30,-15,-8,-4,0,4,8,15,30,60,200,1000]; r=[(int(x),round(float(a[q].mean()),2),int(q.sum())) for x,y in zip(e[:-1],e[1:]) for q in [(w==c)&(m>=x)&(m<y)&(t>=lo)&(t<hi)] if q.sum()>9]
                if r: print(n[:7],lo,hi,['trigger','prev','P'][c],r)
