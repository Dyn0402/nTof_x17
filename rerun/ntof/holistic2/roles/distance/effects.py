"""Effect of the chamber distance on results: straight-line toy. Source = capsule at (-12,-35,-6) mm (length 55, radius 10, isotropic). For each hypothesis the data are
'taken' at true distance d0+delta and analysed (or simulated) with d0. Same random numbers, so derivatives are exact to the toy. No scattering."""
import numpy as np
from ntof_tracking.reco import geometry as G
rng=np.random.default_rng(3); N=6_000_000
def src(n): r=10*np.sqrt(rng.random(n)); f=2*np.pi*rng.random(n); return np.c_[-12+r*np.cos(f),-35+rng.uniform(-27,27,n),-6+r*np.sin(f)]
def iso(n): c=rng.uniform(-1,1,n); f=2*np.pi*rng.random(n); s=np.sqrt(1-c*c); return np.c_[s*np.cos(f),c,s*np.sin(f)]
def hit(P,V,a,dc,ds):
    """dc: shift of the strip plane, ds: shift of wall + plastic + liquid of the arm"""
    w,u=G.W_HAT[a],G.U_HAT[a]; vn=V@w; f=vn>1e-6; k=np.where(f,1/np.where(f,vn,1),0); pn=P@w
    def at(d): t=(d-pn)*k; return (P@u)+t*(V@u),P[:,1]+t*V[:,1]
    D=G.STRIP_DIST[a]+dc; xs,ys=at(D); tx,ty=(V@u)*k,V[:,1]*k; c=G.PINWHEEL[a]
    ch=f&(abs(xs+c)<199.5)&(abs(ys)<180)
    ff=G.MM_DIST_X if a in 'BD' else G.MM_DIST_Z; xw,yw=at(ff+127.5+ds); xp,yp=at(ff+G.PLASTIC_W0[a]+10+ds)
    wl=f&(xw>-225)&(xw<175)&(abs(yw)<250); pl=f&(abs(xp+c)<201.7)&(abs(yp)<150)
    return ch,wl&pl,tx,ty,xs,ys
def singles(dc,ds,P,V):
    o={}
    for a in 'AC':
        ch,tr,tx,ty,xs,ys=hit(P,V,a,dc,ds); s=(G.STRIP_DIST[a]+dc)/G.STRIP_DIST[a]     # analysed tangent = true*s (kappa refitted with the assumed S)
        g=(abs(tx*s)<.5)&(abs(ty*s)<.5)
        rx,ry=NX[a]
        # analysis: strips assumed at d0; extrapolate back to the capsule axis plane
        d0=G.STRIP_DIST[a]; w,u=G.W_HAT[a],G.U_HAT[a]; cz=np.array([-12,-35,-6.]); dz=d0-cz@w
        mx=xs-(tx+rx)*s*dz-cz@u; my=ys-(ty+ry)*s*dz+35
        q=ch&tr&g; o[a]=(tr.sum(),q.sum(),(q&(np.hypot(mx,0)<15)).sum(),mx[q].mean(),my[q].mean(),np.percentile(abs(mx[q]),68))
    return o
P,V=src(N),iso(N); NX={a:rng.normal(0,.03,(2,N)) for a in 'AC'}
print('per arm: triggers (wall+plastic), gated tracks with trigger, f(|miss|<15), mean miss x, y')
b=singles(0,0,P,V)
for nm,dc,ds in (('strip plane +1 mm',1,0),('whole arm +1 mm',1,1),('strip plane +2',2,0),('strip plane -5',-5,0)):
    q=singles(dc,ds,P,V)
    for a in 'AC': print(nm,a,'triggers %+.2f%% tracks %+.2f%% tracks/trigger %+.2f%% f15 %.4f->%.4f  miss x %+.2f->%+.2f y %+.2f->%+.2f w68 %.2f->%.2f'%(100*(q[a][0]/b[a][0]-1),100*(q[a][1]/b[a][1]-1),100*(q[a][1]/q[a][0]*b[a][0]/b[a][1]-1),b[a][2]/b[a][1],q[a][2]/q[a][1],b[a][3],q[a][3],b[a][4],q[a][4],b[a][5],q[a][5]))
# pairs: X17 (16.8 MeV from 20.58 MeV, isotropic) and flat-angle pairs
def x17(n):
    M,E=16.8,20.56; p=np.sqrt(E*E-M*M); g=E/M; be=p/E; n0=iso(n); k=iso(n); e=M/2; pe=np.sqrt(e*e-.511**2)
    kp=(k*n0).sum(1); a=(g-1)*pe*kp; q1=pe*k+(a+g*be*e)[:,None]*n0; q2=-pe*k+(-a+g*be*e)[:,None]*n0
    return q1/np.linalg.norm(q1,axis=1)[:,None],q2/np.linalg.norm(q2,axis=1)[:,None]
P,(V1,V2)=src(N),x17(N); th=np.degrees(np.arccos((V1*V2).sum(1)))
def pairs(sh):
    """sh: dict arm -> (dc,ds)"""
    A={a:(hit(P,V1,a,*sh[a]),hit(P,V2,a,*sh[a])) for a in 'ABCD'}; o={}
    def dirn(h,a): s=1+(sh[a][0]+sh[{'A':'C','C':'A','B':'D','D':'B'}[a]][0])/2/G.STRIP_DIST[a]; v=G.W_HAT[a]+(h[2]*s)[:,None]*G.U_HAT[a]+(h[3]*s)[:,None]*G.V_HAT; return v/np.linalg.norm(v,axis=1)[:,None]
    for nm,pr in (('opposite AC',['AC']),('adjacent',['AB','AD','CB','CD'])):
        n=0;dt=[]
        for a,c in pr:
            for i,j in ((0,1),(1,0)):
                h1,h2=A[a][i],A[c][j]; m=h1[0]&h2[0]&(h1[1]|h2[1])&(abs(h1[2])<.5)&(abs(h1[3])<.5)&(abs(h2[2])<.5)&(abs(h2[3])<.5); n+=m.sum()
                t=np.degrees(np.arccos(np.clip((dirn(h1,a)*dirn(h2,c)).sum(1),-1,1)))-th; dt.append(t[m])
        dt=np.concatenate(dt) if n else np.array([0.]); o[nm]=(n,dt.mean(),dt.std())
    return o
z={a:(0,0) for a in 'ABCD'}; b=pairs(z)
print('X17 pairs, both in chambers (|tan|<0.5), one arm triggers; per 1e6 decays:',{k:v[0]/N*1e6 for k,v in b.items()})
for nm,sh in (('all strip planes +1',{a:(1,0) for a in 'ABCD'}),('all arms +1',{a:(1,1) for a in 'ABCD'}),('AC +1 only',{**z,'A':(1,0),'C':(1,0)}),('A +1, C -1',{**z,'A':(1,0),'C':(-1,0)}),('all strip planes +2',{a:(2,0) for a in 'ABCD'})):
    q=pairs(sh); print(nm,{k:'n %+.2f%%, reco-true angle %+.3f deg, extra spread %.3f'%(100*(q[k][0]/b[k][0]-1),q[k][1],q[k][2]) for k in b})
