"""hist8.py -- (1b) and (2): groups by history. 8Li from main triggers, pair level against history, both inside beam windows. Poisson fit per group: N_g(t)=Y_g*S_c(t)+K_g ; S_c common per class (free shape), Y_g free or ~protons."""
from com import *; from scipy.optimize import least_squares
import level
def groups(v,edges): return np.digitize(v,edges)
def a8(lo=20,free=True,cls=(0,1),nq=6,c0=COS.sum(),bars=None):
    """groups: class x quantile of x8 ; K_g = c0 + A8*(x8_g+q)"""
    H=[];X=[];NW=[];QS=[];cc=[]
    ed=[.01,.05,.12,.25,.42]
    for c in cls:
        g=groups(W.x8,ed)
        for k in range(len(ed)+1):
            s=((g==k)&(W.cl==c)).to_numpy()
            if s.sum()<500: continue
            h,a=hist(s,1,bars,lo); H.append(h-a); X.append((W.x8+W.q*np.exp(-.045/tau8))[s].mean()); NW.append(s.sum()); QS.append(W.q[s].sum()); cc.append(c)
    H,X,NW,QS,cc=map(np.array,(H,X,NW,QS,cc))
    def res(p,out=False):
        K=((c0+p[0]*X)*NW*1e-3)[:,None]*np.ones(H.shape[1]); r=[]
        for c in np.unique(cc):
            k=cc==c; y=H[k]-K[k]; S=y.sum(0)/QS[k].sum(); Y=(y.sum(1)/S.sum() if free else QS[k]); m=K[k]+Y[:,None]*S; r.append(((H[k]-m)/np.sqrt(np.maximum(m,1))).ravel())
            if out: print('   yield/proton rel',(Y/QS[k]).round(3),'x8',X[k].round(2),'n',NW[k])
        return np.concatenate(r)
    o=least_squares(res,[9.],diff_step=1e-2); e=(1/(o.jac.T@o.jac)[0,0])**.5
    if lo==20: res(o.x,True)
    return o.x[0],e,2*o.cost,H.size-H.shape[1]*len(np.unique(cc))-(len(H) if free else 0)
if __name__=='__main__':
    for lo in(16,20,25,30):
        for fr in(True,False): print('A8 from',lo,'yield','free' if fr else 'protons','%.2f+-%.2f chi2 %.0f/%d'%a8(lo,fr),flush=True)
    for c in(0,1): print('class',c,'free %.2f+-%.2f chi2 %.0f/%d'%a8(cls=(c,)))
    # pair level by history of the last 7 periods with 8.5 s decay
    x16=sum(lag[:,n]*np.exp(-1.2*(n+1)/12.26) for n in range(7)); 
    print('pairs: K by quartile of protons in the last 8 s, and by dedicated/parasitic')
    qs=np.quantile(x16,[.25,.5,.75])
    for k in range(4):
        s=np.digitize(x16,qs)==k; o=level.icpt(25,sel=s,n=4.7); print(' q',k,'x16 %.2f x8 %.3f K %.2f+-%.2f'%(x16[s].mean(),o[4],o[0][0],o[1][0]))
    for c in(0,1): s=(W.cl==c).to_numpy(); o=level.icpt(25,sel=s,n=4.7); print(' class',c,'x8 %.3f K %.2f+-%.2f chi2 %.0f/%d'%(o[4],o[0][0],o[1][0],o[2],o[3]))
