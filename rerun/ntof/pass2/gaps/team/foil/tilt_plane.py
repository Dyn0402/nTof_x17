"""tilt.py -- timing-free test of the cathode shape: residual of the fitted angle on the line angle, against the gradient of the gap map (from T) at the line's position. Prediction: offset = a dg/dx, a = 0.4-0.5 (0 for a flat equipotential with lost charge or for a readout effect)."""
from fl import *; import gap_lines as GL; import pandas as pd
rng=np.random.default_rng(8); z=np.load(H/'map2.npz'); C=z['C']; GN={'A':28.0,'C':28.6,'D':26.1}; TN={'A':704.5,'C':934.,'D':855.}
def smooth(T,N,s):
    k=np.isfinite(T); W=np.where(k,N,0.); c=np.arange(-200+12.5,200,25.); U,Vv=np.meshgrid(c,c); g=np.full(T.shape,np.nan); gu=g.copy(); gv=g.copy()
    for a in range(16):           # local plane fit (Gaussian weight) -> value and gradient, defined also next to holes
        for b in range(16):
            du,dv=U-U[a,b],Vv-Vv[a,b]; w=np.sqrt(np.minimum(W,300)*np.exp(-(du**2+dv**2)/2/s**2)); q=k&(w>.3)
            if q.sum()<7 or not k[a,b]: continue
            A=np.stack([np.ones(q.sum()),du[q],dv[q]],1)*w[q][:,None]
            if np.linalg.cond(A)>500: continue
            r=np.linalg.lstsq(A,T[q]*w[q],rcond=None)[0]; g[a,b],gu[a,b],gv[a,b]=r
    return g,gu,gv
for arm in 'ACD':
    T=z[f'{arm}_T'].copy(); T[(abs(z[f'{arm}_Tx']-z[f'{arm}_Ty'])>120)|(T<450)|(T>1450)]=np.nan
    gap=GN[arm]*(T/TN[arm])**.63; g,gu,gv=smooth(gap,z[f'{arm}_n'],30.); D=GL.load(arm); print(arm,'rms grad x,y',np.nanstd(gu).round(4),np.nanstd(gv).round(4))
    for p,gr,go in (('x',gu,gv),('y',gv,gu)):
        d=D[p]; a=np.floor((d['v']+200)/25).astype(int); b=np.floor((d['u']+200)/25).astype(int); ok=(a>=0)&(a<16)&(b>=0)&(b<16); a,b=a.clip(0,15),b.clip(0,15)
        s=np.sign(np.sum(d['j']*d['w'])); G1,G2,L=gr[a,b],go[a,b],np.log(gap[a,b]/GN[arm]); ok&=np.isfinite(G1+L)&(abs(d['j'])<.5)
        j,w,G1,G2,L=d['j'][ok],s*d['w'][ok],G1[ok],G2[ok],L[ok]
        uu,vv=d["u"][ok]/200,d["v"][ok]/200
        def fit(i):
            A=np.stack([np.ones(len(i)),j[i],j[i]*L[i],G1[i],G2[i],uu[i],vv[i]],1); m=np.ones(len(i),bool)
            for _ in range(4):
                c=np.linalg.lstsq(A[m],w[i][m],rcond=None)[0]; r=w[i]-A@c; m=abs(r)<3*1.4826*np.median(abs(r[m]))
            return np.r_[c,1.4826*np.median(abs(r[m]))]
        f=fit(np.arange(len(j))); n=60; e=np.std([fit(rng.integers(0,len(j),len(j))) for _ in range(n)],0)
        # spatial null: gradient map shifted/rotated copies
        null=[]
        for su,sv in ((1,0),(0,1),(1,1)):
            Gn=(gr[::(-1 if sv else 1),::(-1 if su else 1)])[a[ok],b[ok]]; q=np.isfinite(Gn); A=np.stack([np.ones(q.sum()),j[q],j[q]*L[q],Gn[q]],1); r=w[q]-A[:,:3]@f[:3]; m=abs(r)<4*f[7]; null.append(np.linalg.lstsq(A[m],w[q][m],rcond=None)[0][3])
        print(f'  {arm} {p} n {len(j)} sign(w,j) {s:+.0f}  a = {f[3]:+.3f} +- {e[3]:.3f}  cross {f[4]:+.3f} +- {e[4]:.3f}  mirrored maps',np.round(null,2),' dkappa/dln g %.2f +- %.2f'%(f[2]/f[1],e[2]/f[1]),'resid %.3f'%f[7])
