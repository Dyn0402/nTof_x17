"""scan.py -- blind element test. Data: singles between 60 and 300 us, smooth background (cubic spline knots) + amplitude*template(element, height). chi2 for every isotope mix; height free 18.3-20.6 m."""
import sys; from toa import *; from toa import _x
import re; from scipy.interpolate import BSpline
def data(src):
    if src=='theirs':
        Y=0
        z=np.load('../flight/d/f_224672.npz'); TE=z['TE']/1e3
        for k in z.files:
            if k[:5]=='H_PSS': Y=Y+z[k].sum(0)[:,3:13].sum(1)
        return Y,TE
    r,trees=src.split(':'); return load(int(r),trees.split(','))
def reb(Y,TE,lo,hi,n):
    i0=np.searchsorted(TE,lo); m=(np.searchsorted(TE,hi)-i0)//n; e=TE[i0:i0+m*n+1:n]; return Y[i0:i0+m*n].reshape(m,n).sum(1),np.sqrt(e[1:]*e[:-1])
def design(T,nk):
    x=np.log(T); x=(x-x[0])/(x[-1]-x[0])*(1-1e-9); k=np.r_[[0]*3,np.linspace(0,1,nk),[1]*3]; return np.array([BSpline(k,np.eye(nk+2)[i],3)(x) for i in range(nk+2)]).T
def chi(v,T,B,S):
    w=1/np.sqrt(np.maximum(v,1)); D=np.c_[B,S*v.mean()/max(S.max(),1e-30)] if S is not None else B
    c,*_=np.linalg.lstsq(D*w[:,None],v*w,rcond=None); return (((v-D@c)*w)**2).sum(),c
if __name__=='__main__':
    Y,TE=data(sys.argv[1]); v,T=reb(Y,TE,65,300,int(sys.argv[2]) if len(sys.argv)>2 else 4); nk=12; B=design(T,nk)
    c0,_=chi(v,T,B,None); print('bins',len(v),'background only chi2',round(c0))
    el={}
    for f in sorted(os.listdir(G)):
        m=re.match(r'(\d+)_(\d+|nat)_([A-Za-z]+)\.z',f)
        if m and 9<=int(m[1])<=92: el.setdefault((int(m[1]),m[3]),[]).append((f[:-2],int(m[2]) if m[2]!='nat' else 2*int(m[1])))
    ab={'35_79_Bromine':.507,'35_81_Bromine':.493,'47_107_Silver':.518,'47_109_Silver':.482,'51_121_Antimony':.572,'51_123_Antimony':.428}
    R=[]; HS=np.arange(18.3,20.6,.04)
    for (z,n),L in el.items():
        for iso in ([[q] for q in L]+([L] if z in (35,47,51) else [])):   # isotopes one by one; natural mix for Br, Ag, Sb
            try:
                S0=[sum(ab.get(q[0],1.)*sig(q[0],h,0,T,q[1]) for q in iso)*(T/100)**.0 for h in HS]
            except Exception as e: continue
            X=[(chi(v,T,B,s),h) for s,h in zip(S0,HS) if s.max()>0]; X=[(c[0],h,c[1][-1]) for c,h in X if c[1][-1]>0]
            if X: q=min(X); R.append((c0-q[0],'+'.join(a[0] for a in iso),q[1],q[2]))
            for a in iso: 
                if len(iso)==1 and z!=35: _x.pop(a[0],None)
    R.sort(reverse=True)
    for r in R[:14]: print(f'gain in chi2 {r[0]:8.0f}  {r[1]:34s} H {r[2]:.2f} m  amplitude {r[3]:.3f}')
    print('isotopes tried',len(R))
