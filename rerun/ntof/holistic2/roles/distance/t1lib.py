"""T1 estimator. For a muon through ref chamber R (direction tx,ty in R's local frame, tx along u_R, ty along +y, d/dw) and chamber O (position only):
   ty_R * L = tx_R * s * (y_O - y_R - y0) * sgn ,  L = distance along u_R from the strip point in R to the plane of O = L0 + delta.
Unbiased moment equations: weights use positions only, so noise of the angles does not bias delta."""
import numpy as np, pandas as pd
from ntof_tracking.reco import geometry as G
D='/media/ucla/work/ntof_pass2/holistic2/distance/'
def load(ro,q=True,nm='',best=True):
    r,o=ro; d=pd.read_parquet(D+f'cache/pair_{ro}.parquet')
    if q: d=d[d.x_quality_ok&d.y_quality_ok&d.y_quality_ok_o]
    wr,ur,wo,uo=G.W_HAT[r],G.U_HAT[r],G.W_HAT[o],G.U_HAT[o]; s=np.sign(ur@wo)
    P=d[['p0_x','p0_y','p0_z']].to_numpy(float); Q=d[['p0_x_o','p0_y_o','p0_z_o']].to_numpy(float)
    e=pd.DataFrame(dict(tag=d.tag.values,ev=d.event_id.values,run=d.run.values,xr=d.x_local.values,yr=P[:,1],yo=Q[:,1],xo=d.x_local_o.values,
        tx=d['tanx'+nm].to_numpy(float)*s,ty=d['tany'+nm].to_numpy(float),L=G.STRIP_DIST[o]-s*(P@ur),W=G.STRIP_DIST[r]-Q@wr,tyo=d['tany_o'].to_numpy(float),txo=d['tanx_o'].to_numpy(float),
        gated=d.gated.values.astype(bool),go=d.gated_reco_o.values.astype(bool),nxo=d.x_n_strips_o.values,xq=d.x_n_strips.values,sr=(d.x_slope_reliable&d.y_slope_reliable).values,yt0o=d.y_t0_o.values,yt0=d.y_t0.values,xt0=d.x_t0.values))
    # moving inwards (dw<0): u toward O means tx<0 in d/dw.  define slopes per unit INWARD path: a=-tx (towards O), b=-ty
    e['a']=-e.tx; e['b']=-e.ty
    e['dy']=e.yo-e.yr
    e['txt']=e.L/e.W.clip(lower=1)          # position-only estimate of the slope towards O
    e['ry']=e.dy-e.b/e.a*e.L
    e['rz']=e.W-e.L/e.a
    if best:
        e['c']=np.hypot(e.ry/8,e.rz/30); e=e.sort_values('c').drop_duplicates(['tag','ev'])
    return e
def solve(e,ncut=4,y0free=True,extra=None):
    """b*(L+delta) - a*(dy-y0)=0 ; instruments 1, dy (positions). Iterated clip on ry."""
    m=np.ones(len(e),bool); L,a,b,dy=(e[k].to_numpy(float) for k in ('L','a','b','dy')); de=y0=0.
    for _ in range(12):
        s2=1/(L**2+dy**2)                       # angle noise dominates: var ~ sig^2 (L^2+dy^2)
        X=np.c_[b,a]; Z=np.c_[dy,np.ones(len(e))]*s2[:,None]; Y=a*dy-b*L
        A=(Z*m[:,None]).T@X; B=(Z*m[:,None]).T@Y
        p=np.linalg.solve(A,B) if y0free else np.array([B[0]/A[0,0],0.])
        res=(Y-X@p)*np.sqrt(s2); sg=1.4826*np.median(np.abs(res[m]-np.median(res[m]))); m2=np.abs(res)<ncut*sg
        if (m2==m).all(): break
        m=m2
    u=(Z*(res/np.sqrt(s2))[:,None])[m]; Ai=np.linalg.inv(A); C=Ai@(u.T@u)@Ai.T
    return dict(n=int(m.sum()),delta=p[0],err=np.sqrt(C[0,0]),y0=p[1],y0e=np.sqrt(C[1,1]),sig=sg)
def solve3(e,ncut=4,kap=True,cshift=0.):
    """b*(L+delta)*(1+k) = a*(dy-y0): linear in (delta', k, y0); instruments dy, dy*(L-Lm), 1 (positions only)."""
    L,a,b,dy=(e[k].to_numpy(float) for k in ('L','a','b','dy')); m=np.ones(len(e),bool); Lm=np.median(L)
    s2=1/(L**2+dy**2); Y=a*dy-b*L
    X=np.c_[b,a,b*(L-Lm)][:,:3 if kap else 2]; Z=(np.c_[dy,np.ones(len(e)),dy*(L-Lm)/50][:,:3 if kap else 2])*s2[:,None]
    for _ in range(15):
        A=(Z*m[:,None]).T@X; p=np.linalg.solve(A,(Z*m[:,None]).T@Y); r=(Y-X@p)*np.sqrt(s2)
        sg=1.4826*np.median(np.abs(r[m]-np.median(r[m]))); m2=np.abs(r)<ncut*sg
        if (m2==m).all(): break
        m=m2
    u=(Z*(r/np.sqrt(s2))[:,None])[m]; Ai=np.linalg.inv(A); C=Ai@(u.T@u)@Ai.T
    k=p[2] if kap else 0.
    # b*(L + p0 + k(L-Lm)) = b*((1+k)L + p0 - k Lm)  => delta = (p0-k Lm)/(1+k)
    de=(p[0]-k*Lm)/(1+k)
    if kap:
        J=np.array([1/(1+k),0,-Lm/(1+k)-(p[0]-k*Lm)/(1+k)**2]); v=J@C@J
    else: v=C[0,0]
    return dict(n=int(m.sum()),delta=de,err=np.sqrt(v),k=k,ke=np.sqrt(C[2,2]) if kap else 0,atLm=p[0],atLme=np.sqrt(C[0,0]),y0=p[1],Lm=Lm)
