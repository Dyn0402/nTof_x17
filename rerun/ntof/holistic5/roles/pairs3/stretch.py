"""stretch.py -- width of single 12B tracks at the capsule plane, data against Geant4 (muon errors only): template stretched by f about its centre, shift free, background as single3. Central mesh bins |p| < 100 mm. Second fit: Gaussian angle error s instead of a stretch. -> stretch.csv"""
import sys; sys.argv=['x']
from single3 import *
def fit(D,S0s,CO,view):
    ip,ic=(0,1) if view=='horiz' else (2,3); r=[]
    for lo in np.arange(-100,100,40.):
        k=(D[ip]>=lo)&(D[ip]<lo+40); co=CO[ic][(CO[ip]>=lo-20)&(CO[ip]<lo+60)]
        if k.sum()<100: continue
        for nm,S in S0s:
            m=(S[ip]>=lo)&(S[ip]<lo+40); c0=np.median(S[ic][m]); n=np.histogram(D[ic][k]-c0,np.arange(-H,H+.1,4.))[0]; xb=np.arange(-H,H-.1,4.)+2; g=np.exp(-.5*(np.arange(-3,4)*2/4.)**2); cb=np.histogram(co-c0,np.arange(-H,H+.1,4.))[0].astype(float); cb=np.convolve(cb,g/g.sum(),'same')+.01; cb/=cb.sum(); h=np.histogram(S[ic][m]-c0,ED)[0].astype(float); h=np.convolve(h,g/g.sum(),'same'); x=(ED[1:]+ED[:-1])/2
            for f in (np.arange(.8,1.61,.05) if nm==0 else (1.,)):
                L=1e18
                for d in np.arange(-9,9.1,1.5):
                    t=np.interp((xb-d)/f,x,h); t=t/t.sum()
                    for a in np.arange(0,.61,.1):
                        for q in np.arange(0,.91-a,.05): L=min(L,-(n*np.log((1-a-q)*t+a/len(t)+q*cb+1e-9)).sum())
                r.append((lo,nm,f,L))
    r=pd.DataFrame(r,columns=['lo','s','f','L']).groupby(['s','f']).L.sum().reset_index(); return r
def par(x,y): j=int(np.clip(np.argmin(y),2,len(x)-3)); p=np.polyfit(x[j-2:j+3],y[j-2:j+3],2); return -p[1]/2/p[0],(1/2/p[0])**.5 if p[0]>0 else np.nan
S,_=simlib.read([HERE+'/dig/'+t for t in ('d1','s1','s2')]); d=dat(); do=dat(True); O=[]
for a in 'ACD':
    X=[(s,simarm(S,a,8,s)) for s in (0,.015,.03,.045,.06)]; D,CO=datarm(d,a),datarm(do,a)
    for v in ('horiz','height'):
        D_,X_,C_=D,X,CO
        if v=='height': f=lambda Z,lo,hi:tuple(q[(np.abs(Z[1]+12)>=lo)&(np.abs(Z[1]+12)<hi)] for q in Z); C_=f(D,50,100); D_=f(D,0,20); X_=[(s,f(q,0,20)) for s,q in X]
        r=fit(D_,X_,C_,v); z=r[r.s==0]; b=par(z.f.to_numpy(),z.L.to_numpy()); y=r[r.f.round(3)==1.]; O.append(dict(arm=a,view=v,n=len(D_[0]),stretch=b[0],e=b[1],**{f'dL s{1e3*s:.0f}':l-r.L.min() for s,l in zip(y.s,y.L)},dL_stretch=z.L.min()-r.L.min(),w_sim=np.percentile(np.abs(X_[0][1][1 if v=='horiz' else 3]-np.median(X_[0][1][1 if v=='horiz' else 3])),68))); print(O[-1],flush=True)
pd.DataFrame(O).to_csv('stretch.csv',index=False)
