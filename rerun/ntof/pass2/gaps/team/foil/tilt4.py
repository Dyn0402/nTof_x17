"""tilt4.py -- cathode or board? Common tilt coefficient a (both views) of w = c + j(k + m ln g) + a dg/dx + plane + quadratic, outward local frame. Cathode a = -1/2, mesh a = +1/2 (derivation on the board).
Null = the same fit with surrogate gap maps on the same lines and mask: 8 symmetries of every chamber's map (own identity excluded) and smooth random fields with the own map's rms and correlation length.
Attenuation = recovery of a when a tilt of -0.5 grad(g) from one half-sample map is injected and fitted with the map of the other half."""
from fl import *; import gap_lines as GL
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(8); z=np.load(H/'map2.npz'); GN={'A':28.0,'C':28.6,'D':26.5}; TN={'A':704.5,'C':934.,'D':880.}
src=open(H/'tilt.py').read(); exec(src[src.index('def smooth'):src.index("for arm in 'ACD'")])
FR={'Ax':1,'Ay':1,'Cx':1,'Cy':-1,'Dx':-1,'Dy':1}
syms=[lambda M:M,lambda M:M[::-1],lambda M:M[:,::-1],lambda M:M[::-1,::-1],lambda M:M.T,lambda M:M.T[::-1],lambda M:M.T[:,::-1],lambda M:M.T[::-1,::-1]]
def gmap(arm,k='T'):
    T=z[f'{arm}_{k}'].copy(); T[(abs(z[f'{arm}_Tx']-z[f'{arm}_Ty'])>120)|(T<450)|(T>1450)|~np.isfinite(z[f'{arm}_T'])]=np.nan; return GN[arm]*(T/TN[arm])**.6
MAPS={a:gmap(a) for a in 'ACD'}
def fill(M):
    k=np.isfinite(M); w=gaussian_filter(k.astype(float),1.5); return np.where(k,M,gaussian_filter(np.where(k,M,0),1.5)/np.maximum(w,1e-6))
for arm in 'ACD':
    g0=MAPS[arm]; N=z[f'{arm}_n']; mask=np.isfinite(g0); D=GL.load(arm); L={}
    for p in 'xy':
        d=D[p]; a=np.floor((d['v']+200)/25).astype(int); b=np.floor((d['u']+200)/25).astype(int); ok=(a>=0)&(a<16)&(b>=0)&(b<16)&(abs(d['j'])<.5); a,b=a.clip(0,15),b.clip(0,15); ok&=mask[a,b]
        s=np.sign(np.sum(d['j']*d['w'])); f=FR[arm+p]; u,v=d['u'][ok]/200,d['v'][ok]/200; L[p]=(a[ok],b[ok],f*d['j'][ok],f*s*d['w'][ok],np.stack([np.ones(ok.sum()),u,v,u*u,u*v,v*v],1))
    def fit(M,idx=None,inj=None):
        g,gu,gv=smooth(np.where(mask,M,np.nan),N,30.); As,ys=[],[]
        for q,(p,gr) in enumerate((('x',gu),('y',gv))):
            a,b,j,w,P=L[p]; i=np.arange(len(j)) if idx is None else idx[p]; a,b,j,w,P=a[i],b[i],j[i],w[i],P[i]; G=gr[a,b]; l=np.log(g[a,b]/GN[arm]); k=np.isfinite(G+l)
            if inj is not None: w=w-.5*inj[q][a,b]; k&=np.isfinite(w)
            B=np.zeros((k.sum(),17)); B[:,0]=G[k]; B[:,1+8*q:7+8*q]=P[k]; B[:,7+8*q]=j[k]; B[:,8+8*q]=(j*l)[k]; As.append(B); ys.append(w[k])
        A,y=np.concatenate(As),np.concatenate(ys); m=np.ones(len(y),bool)
        for _ in range(4): c=np.linalg.lstsq(A[m],y[m],rcond=None)[0]; r=y-A@c; m=abs(r)<3*1.4826*np.median(abs(r[m]))
        return c[0]
    a0=fit(g0); e=np.std([fit(g0,{p:rng.integers(0,len(L[p][0]),len(L[p][0])) for p in 'xy'}) for _ in range(25)])
    null=[fit(S(fill(MAPS[o]))) for o in 'ACD' for i,S in enumerate(syms) if not (o==arm and i==0)]
    sd=np.nanstd(g0); dm=np.nanstd(np.diff(g0,axis=0)); best=min(np.arange(.6,3.1,.2),key=lambda s:abs(np.std(np.diff((lambda F:F/F.std()*sd)(gaussian_filter(np.random.default_rng(1).normal(size=(64,64)),s)),axis=0))-dm))
    for _ in range(60):
        F=gaussian_filter(rng.normal(size=(40,40)),best)[12:28,12:28]; null.append(fit(GN[arm]+F/F.std()*sd))
    null=np.array(null)*1.
    h0,h1=gmap(arm,'Th0'),gmap(arm,'Th1'); at=np.nan
    if np.isfinite(h0).sum()>40: g_=smooth(np.where(mask,h0,np.nan),N/2,30.); at=(fit(h1,inj=g_[1:])-fit(h1))/-.5
    s=np.hypot(null.std(),e); mu=.5*min(at if np.isfinite(at) else 1,1); from scipy.stats import t as Tt
    lr=lambda pdf:pdf(-mu)/pdf(mu); G=lr(lambda m:np.exp(-(a0-m)**2/2/s**2)); S_=lr(lambda m:Tt.pdf((a0-m)/s,4))
    print(f'{arm}: a = {a0:+.3f} +- {e:.3f} (stat), null mean {null.mean():+.3f} sd {null.std():.3f} (sym {null[:23].std():.2f}, random {null[23:].std():.2f}), corr length {best*25:.0f} mm, attenuation {at:.2f} -> expected -/+{mu:.2f}; p(null <= a) = {(null<=a0).mean():.3f}; LR cathode/mesh Gauss {G:.3g}, Student-4 {S_:.3g}',flush=True)
