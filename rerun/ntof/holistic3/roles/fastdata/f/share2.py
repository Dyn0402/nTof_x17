"""share2.py -- the 478 keV share again: background = none + h (3He - none), h FIXED (0, 0.3, 1); three amplitude ranges; also wall ends' gain ratio against the height of the disc. Table of medians over 32 ends. -> f/share2.csv"""
import sys; sys.argv=sys.argv[:1]; sys.path.insert(0,'f')
from share import *
i,j=np.searchsorted(TE,[.99,19.9]); out=[]; PT=None
def fit2(tag,h,lo,hi,i0=i,i1=j,free=True):
    d,nm=mc(tag); W=nbeam(TE[i0],TE[i1])*.94/nm; O=[]
    for a in 'ABCD':
        m=d[d[:,1]==G4[a]]
        for g in range(4):
            K=S.W.k[f'{a}{g+1}']; lam=S.W.lam_mm[f'{a}{g+1}']
            for end in(1,2):
                E0=m[:,17+3*g]; vv=np.where(E0>0,m[:,19+3*g]/np.maximum(E0,1e-6),0); x=E0*.5*np.exp((1 if end==1 else -1)*vv/lam); x=np.repeat(x[x>.01],5); z=np.random.default_rng(5).standard_normal(len(x)); k0=f'H_WAL{a}{2*g+end}'
                b,o,t=(H[k0][i0:i1].sum(0)/q for H,q in((B,qB),(N,qN),(T,qT))); y=b-o-h*(t-o); u0=None
                def mod(p): return np.histogram(x*np.exp(p[0])*(1+np.exp(p[1])*z*np.sqrt(.15/np.maximum(x,.02))),AE)[0]*W/5
                def chi(p,full=0):
                    s,r=np.exp(p)
                    if not .6*K<s<1.4*K or not .04<r<.4: return 1e9
                    u=(AE[:-1]>=K*lo/2)&(AE[1:]<=K*hi/2); M=mod(p)[u]; Y=y[u]; v=(b/qB+o/qN+t/qT*h)[u]+(.03*Y)**2+(M*0+1); c=(M*Y/v).sum()/(M*M/v).sum(); q=((Y-c*M)**2/v).sum(); return (c,q,u.sum()) if full else q
                best=min((minimize(chi,[np.log(s),np.log(r)],method='Nelder-Mead',options=dict(maxiter=80)) for s in(.85*K,K) for r in(.12,.22)),key=lambda q:q.fun)
                if best.fun>1e8: continue
                c,q,nb=chi(best.x,1); O.append(dict(tag=tag,h=h,lo=lo,hi=hi,arm=a,ch=f'{a}{g+1}',end=end,k=np.exp(best.x[0])/K,res=np.exp(best.x[1]),share=c,chi2=q/max(nb-3,1)))
    return pd.DataFrame(O)
if __name__=='__main__':
    for tag in('G21a','G31a'):
        for h in(0,.3,1.):
            for lo,hi in((.13,.34),(.16,.42),(.13,.5)):
                if tag=='G31a' and (lo,hi)!=(.13,.34): continue
                r=fit2(tag,h,lo,hi); out.append(r); g=r[r.chi2<12]; print(tag,h,lo,hi,'median %.3f, mean of good %.3f rms %.3f n %d; arms'%(r.share.median(),g.share.mean(),g.share.std(),len(g)),g.groupby('arm').share.mean().round(2).to_dict(),'k %.2f res %.2f chi2 %.1f'%(r.k.median(),r.res.median(),r.chi2.median()),flush=True)
    pd.concat(out).to_csv('f/share2.csv',index=False)
