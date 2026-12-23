"""gap from raw waveforms, no velocity, no pass fit, no template:
 s(t) = displacement of the strip centroid of sample t relative to the event's mean position, per unit true tan (robust regression over events).
 extent = s(end edge) - s(start edge), edges = 50 % points of the median column (linear interpolation).
 also speed = slope of s(t) over the inner column, and FWHM of the column."""
import sys,glob,numpy as np
R='/home/dylan/PycharmProjects/nTof_x17/';sys.path[:0]=[R,R+'rerun/model_audit/followups/fa_gas_v_tilt']
import colsum
def events(W,noise,pos,dead):
    r=colsum.cluster(W,noise,pos,dead)
    if r is None or r[1]<5 or r[2]!=1 or r[5]>=3370:return None
    ch=r[0];w=W[ch].astype(float);x=pos[ch];S=w.sum(0);pk=S.max()
    if pk<=0:return None
    wc=np.where(w>0,w,0) if False else w
    c=(wc*x[:,None]).sum(0)/np.where(S>.12*pk,S,np.nan);c[(c<x.min()-1)|(c>x.max()+1)]=np.nan
    tot=np.nansum(np.where(S>.12*pk,S*c,0))/np.sum(np.where(np.isfinite(c),S,0))
    return c-tot,S/pk,r[3]
def rob(j,y):
    m=np.isfinite(y)
    for _ in range(6):
        if m.sum()<25:return np.nan,np.nan
        a=np.polyfit(j[m],y[m],1);r=y-np.polyval(a,j);sg=1.4826*np.nanmedian(np.abs(r[m]));m=np.isfinite(y)&(np.abs(r)<2.5*sg)
    return a[0],m.sum()
def edges(S):
    m=np.median(S,0);k=np.argmax(m);pl=np.mean(np.sort(m)[-5:]);h=pl/2;i=np.flatnonzero(m>h);a,b=i[0],i[-1]
    lo=a-1+(h-m[a-1])/(m[a]-m[a-1]) if a>0 else 0.;hi=b+(m[b]-h)/(m[b]-m[b+1]) if b<len(m)-1 else np.nan
    return lo,hi
def gap(j,C,S,jmax=.5):
    k=np.abs(j)<jmax;j,C,S=j[k],C[k],S[k];n=S.shape[1];s=np.array([rob(j,C[:,t])[0] for t in range(n)]);lo,hi=edges(S);t=np.arange(n);q=np.isfinite(s)&(t>=lo)&(t<=(hi if np.isfinite(hi) else n));s=s*(np.sign(np.polyfit(t[q],s[q],1)[0]) if q.sum()>3 else 1);ok=np.isfinite(s);f=lambda x:np.interp(x,t[ok],s[ok])
    if not np.isfinite(lo+hi):return dict(ext=np.nan,speed=np.nan,fwhm=np.nan,prod=np.nan),s
    a,b=lo+.25*(hi-lo),lo+.8*(hi-lo);g=np.linspace(a,b,20);sp=np.polyfit(g,f(g),1)[0]/60e-3
    return dict(ext=f(hi)-f(lo),speed=sp,fwhm=(hi-lo)*60,prod=sp*(hi-lo)*60e-3),s
def boot(j,C,S,n=25,seed=0):
    r=np.random.default_rng(seed);b=[gap(j[i],C[i],S[i])[0] for i in(r.integers(0,len(j),len(j)) for _ in range(n))]
    return {k:np.nanstd([q[k] for q in b]) for k in b[0]}
def show(lab,j,C,S,pr=False):
    g,s=gap(j,C,S);e=boot(j,C,S);print(f'{lab:26s} n {len(j):5d} extent {g["ext"]:5.2f}+-{e["ext"]:.2f}  speed {g["speed"]:5.2f}+-{e["speed"]:.2f} FWHM {g["fwhm"]:4.0f} speed*FWHM {g["prod"]:5.2f}+-{e["prod"]:.2f}',flush=True)
    if pr:print('    s(t)',np.round(s,1))
    return g,e
def prep(W,noise,pos,j,ok=None):
    q=[(i,events(W[i].astype(np.float32),noise,pos,np.zeros(512,bool))) for i in range(len(W)) if np.isfinite(j[i]) and (ok is None or ok[i])]
    q=[(i,e) for i,e in q if e is not None];i=np.array([a for a,_ in q])
    return i,np.array([e[0] for _,e in q]),np.array([e[1] for _,e in q]),np.array([e[2] for _,e in q])
if __name__=='__main__':
    for f in sorted(glob.glob('wf/simW_*.npz')):
        z=np.load(f)
        for p in 'xy':
            j=z['t'+p];i,C,S,_=prep(z['W'+p],z['noise'+p],z['pos'+p],j);show(f[8:-4]+' '+p,j[i],C,S,p=='x')
