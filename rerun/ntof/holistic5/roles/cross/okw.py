"""okw.py [tag] -- 68 % widths of line distance (mm) and kink (mrad) at 20-60 mm: aim-box sample against the full isotropic source, angle errors of muons only (s=0). Data from pairs3/ok.csv. -> okw.csv"""
import sys; from xs import *
RUN=sys.argv[1] if len(sys.argv)>1 else ''
sys.argv=['x']; os.chdir(P2); from model3 import spec,F12; os.chdir(HERE)
def obs(P1,T1,P2_,T2):
    a=P1[:,:2]-P1[:,2:]*T1; b=P2_[:,:2]-P2_[:,2:]*T2; m=(a+b)/2; k=T2-T1; o=b-a; return pd.DataFrame(dict(ox=o[:,0],oy=o[:,1],kx=k[:,0],ky=k[:,1],r=np.abs(m[:,0]+12.2),y=m[:,1]+35))
def mc(j,s=0.,rep=4,seed=1):
    r=np.random.default_rng(seed); k=np.tile(np.arange(len(j)),rep); P=[];T=[]
    for i in '12':
        p=j[[f'g{c}{i}' for c in 'xyz']].to_numpy(float)[k]; v=j[[f'p{c}{i}' for c in 'xyz']].to_numpy(float)[k]; q=v[:,:2]/v[:,2:]; a=j['arm'+i].to_numpy()[k]; e=np.zeros_like(q)
        for l,c in ((2,'A'),(3,'C')): e[a==l]=simlib.err(q[a==l],c,r,'cos',s)
        P.append(p);T.append(q+e)
    z=obs(P[0],T[0],P[1],T[1]); z['k']=k; return z
def sel(z,lo=20,hi=60): return (z.r>=lo)&(z.r<hi)&(z.y.abs()<45)&(z.kx.abs()<.45)&(z.ky.abs()<.45)&(z.ox.abs()<60)&(z.oy.abs()<60)
def st(z,w):
    out={}
    for c,f in (('ox',1),('oy',1),('kx',1e3),('ky',1e3)): x=np.abs(z[c].to_numpy()); i=np.argsort(x); u=np.cumsum(w[i]); out[c]=f*x[i][min(np.searchsorted(u,.68*u[-1]),len(x)-1)]
    return out
def AC(J): return J[((J.arm1==2)&(J.arm2==3))|((J.arm1==3)&(J.arm2==2))].reset_index(drop=True)
if __name__=='__main__':
    J=AC(crossing()); R=[]; M=mc(J); M['w']=(J.wt.to_numpy()/4)[M.k]; M['cls']=J.cls.to_numpy()[M.k]; M['part']=J.part.to_numpy()[M.k]; M['ke']=J.ke2.to_numpy()[M.k]; M['T1']=J.T1.to_numpy()[M.k]
    for lab,sl in (('8-26',1),('26-76',2)):
        sp=spec(M.T1.to_numpy(),F12[sl])
        for nm,k in [('aim box only',M.part=='in'),('all directions',M.part!='')]+([(c+' '+p,(M.cls==c)&((M.part=='in')|(p=='all'))) for c in ('pl','wa','li','ls') for p in ('in','all')] if sl==2 else []):
            z=M[sel(M)&k]; w=(z.w*sp[z.index]).to_numpy(); q=pd.DataFrame(dict(k=z.k,w=w)).groupby('k').w.sum(); R.append(dict(win=lab,sample=nm,weight=w.sum(),neff=q.sum()**2/(q**2).sum(),ke=(w*z.ke).sum()/w.sum(),T0=(w*z.T1).sum()/w.sum(),low=(w*(z.ke<5)).sum()/w.sum(),**st(z,w)))
    R=pd.DataFrame(R); R.to_csv(f'okw{RUN}.csv',index=False); print(R.round(3).to_string()); print(pd.read_csv('../pairs3/ok.csv').iloc[:2].round(1).to_string())
