"""BA without mirror images: drop tracks that triangulate behind the Mylar walls; add my clicked corners."""
import sys; FR=sys.argv[1] if len(sys.argv)>1 else '0.001'; TG=sys.argv[2] if len(sys.argv)>2 else 'clean'
sys.argv=['x',FR,TG]
from ba3 import *
import scale
px=[]
b=np.load('ba_tight.npz'); scale.c,scale.f,scale.k=b['c'],b['f'],b['k']
for n,d in scale.Pt.items(): px.append([(i,*map(float,scale.back(i,220,p))) for i,p in d.items()])
json.dump(px,open('clicks0.json','w'))
f=np.full(5,FP);k=np.array([-0.0233,0.]);c=cams.copy(); c[1]=pnp(c,f,k,1,(0,2,3))
def real(X): 
    o=np.maximum(abs(X[:,0]),abs(X[:,2]))
    return ~((o>195)&(X[:,1]<212)) & (o<900)&(X[:,1]>-900)&(X[:,1]<700)
TT=T
for fsc,cut in ((8,25),(3,8),(1,4)):
    X=np.array([tri(c,f,k,o) for o in TT]); g=real(X); TT=[t for t,q in zip(TT,g) if q]
    c,f,k,X,res,a,j,s=solve(c,f,k,TT+px*20,fs=fsc)
    w=np.zeros(len(TT)+20*len(px)); np.maximum.at(w,j,res); print(len(TT),'med',np.median(res).round(2),'f',f.round(0),'k',k.round(4),'clicks',w[-3:].round(1),flush=True)
    TT=[t for t,q in zip(TT,w) if q<cut]
print([sum(any(o[0]==i for o in t) for t in TT) for i in range(5)]); print(c.round(3))
np.savez(f'ba_{TG}.npz',c=c,f=f,k=k,X=X[:len(TT)] if len(X)==len(TT) else np.array([tri(c,f,k,o) for o in TT]))
