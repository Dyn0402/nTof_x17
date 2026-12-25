"""bendfit.py -- a curved-track version of the pass-2 forward model for one plane: centre(u) = p0 + w u + s g(u), g = (2u/U-1)^2 - 1/3, U = gap/v.
s [mm] is the end-to-middle displacement.  t0 fixed at the straight fit's value.  Gauss-Newton on (p0, w, s) with the charge profile re-solved (NNLS)."""
import numpy as np
from wft import model as wm
def matrix(plane,pos,p0,w,t0,s,U,hyper):
    t0q=round(t0/wm.T0_STEP)*wm.T0_STEP; Hs=wm._rc_tensors(plane,t0q,'x')
    ua=np.arange(wm.K)*wm.DT; g=lambda u:(2*np.clip(u,0,U)/U-1)**2-1/3.
    pa=p0+w*ua+s*g(ua); pb=p0+w*(ua+wm.DT)+s*g(ua+wm.DT); pc=.5*(pa+pb); half=.5*abs(pb-pa)
    s0=float(hyper.get(f'sigma_p0_{plane}',hyper['sigma_p0'])); var=s0**2+hyper['Dp']**2*wm.UK+half**2/3.
    D=float(hyper.get(f'rc_D_{plane}',0.)); F0=wm._fractions_sig(pos,pc,np.sqrt(var)); M=np.einsum('ik,tk->itk',F0,Hs[0])
    if D>0:
        Fp=F0
        for j,e in enumerate(wm.RC_EDGES[1:]):
            Fj=wm._fractions_sig(pos,pc,np.sqrt(var+2*D*e)); M+=np.einsum('ik,tk->itk',Fj-Fp,Hs[j+1]); Fp=Fj
    return M.reshape(len(pos)*wm.NSAMP,wm.K)
def bend(P,plane,p0,w,t0,U,hyper=None,free=3,nit=6):
    """returns dict(s, chi_line, chi_bend, w, p0, s_err, q) ; free=2 -> line only"""
    hyper=hyper or wm.HYPER; W,noise,pos,sat=wm.prep_plane(P,plane); Wt=np.repeat(1/noise,wm.NSAMP); ok=~np.asarray(sat).reshape(-1)
    def ev(th):
        M=matrix(plane,pos,th[0],th[1],t0,th[2],U,hyper); c,q=wm._solve_nnls(M,W,noise,sat); return c,q,M
    def run(th,idx):
        c,q,M=ev(th); lam=1e-3; h=np.array([.05,2e-4,.1]); H=None
        for _ in range(nit):
            if q is None: return c,th,q,None
            r=((W.reshape(-1)-M@q)*Wt)[ok]; act=q>0; A=(M*Wt[:,None])[ok][:,act]
            J=[]
            for i in idx:
                t2=th.copy(); t2[i]+=h[i]; J.append((((matrix(plane,pos,t2[0],t2[1],t0,t2[2],U,hyper)-M)@q)/h[i]*Wt)[ok])
            J=np.array(J).T
            if act.any():
                Q,_=np.linalg.qr(A); J=J-Q@(Q.T@J); r=r-Q@(Q.T@r)
            H=J.T@J; g=J.T@r; done=False
            for _k in range(4):
                d=np.linalg.solve(H+lam*np.diag(np.diag(H)+1e-9),g); t2=th.copy(); t2[idx]+=np.clip(d,[-3,-.02,-3][:len(idx)],[3,.02,3][:len(idx)])
                c2,q2,M2=ev(t2)
                if c2<c: dc=c-c2; th,c,q,M=t2,c2,q2,M2; lam/=5; done=dc<.05; break
                lam=max(lam*10,1e-2)
            else: break
            if done: break
        return c,th,q,H
    th=np.array([p0,w,0.]); cl,tl,ql,Hl=run(th,[0,1]); cb,tb,qb,Hb=run(tl.copy(),[0,1,2])
    try: es=float(np.sqrt(np.linalg.inv(Hb)[2,2]))
    except Exception: es=np.nan
    dof=int(ok.sum()); return dict(s=tb[2],s_err=es,chi_line=cl,chi_bend=cb,dof=dof,w_line=tl[1],p_line=tl[0],w_bend=tb[1],q=ql,nsat=int((~ok).sum()))
