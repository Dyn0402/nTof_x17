"""bump2.py -- C2: free Gaussian (mean 0.85-1.55, sigma 0.05-0.20) on a falling exponential, range 0.65-2.15, 1000 toys, position and yield; also two Gaussians fixed at steel and Cu for the argon-derived scale and for the simulated scale"""
from refcommon import *; from bump_test import *; from concurrent.futures import ProcessPoolExecutor
T2=n01(lines(['Cr K','Fe K','Ni K','Cu K'],1/5.71,x2)); GA=GT
def bat(H_,comps):
    """deviance of exp + optional comp for all toys at once"""
    out=np.full(len(H_),np.inf)
    for t in(.2,.3,.45,.7,1.2,5.):
        b=n01(np.exp(-x2/t)); C=np.array([b]+comps); a=np.repeat(H_.sum(1)[:,None],len(C),1)/len(C)
        for _ in range(60 if comps else 1): a=a*((H_/np.maximum(a@C,1e-12))@C.T)
        y=np.maximum(a@C,1e-9); v=2*(y-H_+np.where(H_>0,H_*np.log(np.maximum(H_,1e-9)/y),0)).sum(1); out=np.minimum(out,v)
    return out
def one(a):
    l,h=a; rng=np.random.default_rng(9); r=fit(h,[],False); y=r[1]@r[2]; Z=np.vstack([h,rng.poisson(y,(1000,len(h)))]).astype(float); d0=bat(Z,[]); D=np.array([bat(Z,[g]) for g in GA]); q=d0-D.min(0); j=D[:,0].argmin(); f=fit(h,[GA[j]],False); o=dict(s=l,n=h.sum(),dev0=d0[0],p_gof=np.mean(d0[1:]>=d0[0]),free_dT=q[0],free_p=(np.sum(q[1:]>=q[0])+1)/1001,mean=GR[j][0],sig=GR[j][1],N=f[1][-1])
    for k,t in(('argon scale',T),('sim scale',T2)): q=d0-bat(Z,[t]); o[k+' dT']=q[0]; o[k+' p']=(np.sum(q[1:]>=q[0]-1e-9)+1)/1001; o[k+' N']=fit(h,[t],False)[1][-1]
    return o
if __name__=='__main__':
    d=pool(); d=d[d.good]; A=[]
    for l,c in(('mu',d.mu),('none',d.r_mu.isna())):
        for s in('A1','A2','lowA','lowB','low'): A.append((l+' '+s,np.histogram(d.mb[c&d.S.str.startswith(s)],e2)[0].astype(float)))
    c=d.mu&d.S.str.startswith('low')&~d.sat; A.append(('mu low unclipped',np.histogram(d.mb[c],e2)[0].astype(float)))
    with ProcessPoolExecutor(5) as e: R=pd.DataFrame(e.map(one,A))
    R.to_csv(O+'bump2.csv',index=False); print(R.round(3).to_string()); print('low histogram',A[4][1].astype(int).tolist())
