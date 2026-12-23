"""tilt3.py -- tilt test, final: w = c + j(k + m ln g) + a dg/dx + plane, in the chamber's own frame (u, v, depth from the mesh toward the target); prediction a = -0.4..-0.5 in both views of every chamber.
Null: the same fit with the gap map flipped / rotated / transposed (7 symmetries), gradients recomputed."""
from fl import *; import gap_lines as GL
rng=np.random.default_rng(8); z=np.load(H/'map2.npz'); GN={'A':28.0,'C':28.6,'D':26.1}; TN={'A':704.5,'C':934.,'D':855.}
src=open(H/'tilt.py').read(); exec(src[src.index('def smooth'):src.index("for arm in 'ACD'")])
FR={'Ax':1,'Ay':1,'Cx':1,'Cy':-1,'Dx':-1,'Dy':1}   # sign that turns line tangent j into d(local)/d(outward w): U_HAT, W_HAT of ntof_tracking/reco/geometry.py
syms=[lambda M:M,lambda M:M[::-1],lambda M:M[:,::-1],lambda M:M[::-1,::-1],lambda M:M.T,lambda M:M.T[::-1],lambda M:M.T[:,::-1],lambda M:M.T[::-1,::-1]]
for arm in 'ACD':
    T=z[f'{arm}_T'].copy(); T[(abs(z[f'{arm}_Tx']-z[f'{arm}_Ty'])>120)|(T<450)|(T>1450)]=np.nan; g0=GN[arm]*(T/TN[arm])**.6; N=z[f'{arm}_n']; D=GL.load(arm); out={}
    for si,S in enumerate(syms):
        g,gu,gv=smooth(S(g0),S(N),30.)
        for p,gr in (('x',gu),('y',gv)):
            d=D[p]; a=np.floor((d['v']+200)/25).astype(int); b=np.floor((d['u']+200)/25).astype(int); ok=(a>=0)&(a<16)&(b>=0)&(b<16); a,b=a.clip(0,15),b.clip(0,15); G=gr[a,b]; L=np.log(g[a,b]/GN[arm]); ok&=np.isfinite(G+L)&(abs(d['j'])<.5)
            s=np.sign(np.sum(d['j']*d['w'])); f=FR[arm+p]; j=f*d['j'][ok]; w=f*s*d['w'][ok]; A0=np.stack([np.ones(ok.sum()),j,j*L[ok],G[ok],d['u'][ok]/200,d['v'][ok]/200],1)
            def fit(i):
                A,y=A0[i],w[i]; m=np.ones(len(i),bool)
                for _ in range(4): c=np.linalg.lstsq(A[m],y[m],rcond=None)[0]; r=y-A@c; m=abs(r)<3*1.4826*np.median(abs(r[m]))
                return c[3]
            v=fit(np.arange(len(j)));
            if si==0: out[p]=[v,np.std([fit(rng.integers(0,len(j),len(j))) for _ in range(40)]),len(j)]
            else: out[p].append(v)
    for p in 'xy': o=out[p]; print(arm,p,'n',o[2],'a = %+.2f +- %.2f'%(o[0],o[1]),'null',np.round(o[3:],2),'null rms %.2f'%np.sqrt(np.mean(np.square(o[3:]))))
