"""c3.py -- closure of the capture width fit of c2 (main case: nose, 3-7.5 MeV, 5-12 ms). Toy data at the real counts: captures from a smooth parent (+3 mm jitter) widened by true V, plus the 12B part (late tracks x f, Poisson, scaled with a random amplitude error), plus the fitted background. Template = smoothed bootstrap of the decays. -> c3.csv"""
from beamw import *
src=open('c2.py').read(); exec(src[src.index('def fitv'):src.index('R=[]; CUR')])
def job(a):
    d=data(a,lo=3e6,hi=76e6); d=d[clean(d.x,d.y,a)]; d['s']=(d.x-LC[a]*d.tx)/np.sqrt(1+d.tx**2); d['yt']=d.y-LC[a]*d.ty+35; L=d.t>30; d['s']-=med(d.s[L&d.E.between(3,9)]); cs=pd.read_parquet(f'cap_{a}.parquet'); cs=cs[clean(cs.x,cs.y,a)]
    e=d.t.between(5,12); hi=d.E.between(8.5,12)&(d.s.abs()<40); n1,n2=(hi&e).sum(),(hi&L).sum(); f=n1/n2; k=d.E.between(3,7.5)&d.yt.between(-85,-25); y=np.histogram(d.s[k&e],ED)[0]*1.; lt=np.histogram(d.s[k&L],ED)[0]*f; q=cs[cs.E.between(3,7.5)&cs.yt.between(-85,-25)]; S=(q.s0+q.e).to_numpy(float); S=S-med(S); w=ew(d.E[k&e],q.E,q.w.to_numpy(float),np.arange(3,7.51,.5)); u=pd.factorize(q.id)[0]; n=u.max()+1; o=np.argsort(u,kind='stable'); st=np.searchsorted(u[o],np.arange(n+1)); rng=np.random.default_rng(ord(a)); O=[]
    real=fitv(y,np.sqrt(y+1+lt*f),lt,S,w,3,80); Nc=real[4]; xc=(ED[1:]+ED[:-1])/2; print(a,'decays',n,'real V %.1f +- %.1f'%real[:2],'Ncap %.0f'%Nc,flush=True)
    big=S[rng.choice(len(S),2000000,p=w/w.sum())]+3*rng.normal(size=2000000); z=rng.normal(size=2000000)
    rest=np.maximum(gaussian_filter1d(y-lt-Nc*np.histogram(big+max(real[0]-9,0)**.5*z,ED)[0]/2e6,8.),0)
    for V in(0.,20.,40.,60.,80.):
        m=np.histogram(big+V**.5*z,ED)[0]/2e6*Nc
        for r in range(12):
            b=rng.integers(0,n,n); idx=np.concatenate([o[st[i]:st[i+1]] for i in b]); ids=np.repeat(np.arange(n),st[b+1]-st[b]); t=S[idx]+rng.normal(0,3,n)[ids]; yy=rng.poisson(np.maximum(m+rest+lt*(1+rng.normal()*n1**-.5),0))*1.; v=fitv(yy,np.sqrt(yy+1+lt*f),lt,t,w[idx],3,80); O.append((a,V,r,v[0],v[1]))
    return O
if __name__=='__main__':
    O=pd.DataFrame(job('A')+job('C'),columns='arm V rep fit err'.split()); O.to_csv('c3.csv',index=False); O['b']=O.fit-O.V; print(O.groupby(['arm','V']).b.agg(['mean','std','median']).round(1).unstack(0).to_string())
