"""cl3.py -- closure by smoothed bootstrap. Parent = simulated sample (page births) with a 3 mm jitter per decay. Template = bootstrap of the decays at the REAL number of decays; data = large independent draw from the same parent + Gaussian of true V. Old and new fit. -> cl3.csv"""
from beamw import *
import lib11
def job(a):
    rng=np.random.default_rng(ord(a)+177); q=load(a); w=weight(q,VAR['page']); s=(q.s0+q.e).to_numpy(float); O=[]
    cells=dict(all=np.ones(len(q),bool),e3=(q.E<3.5).to_numpy(),hiE=(q.E>5).to_numpy(),barrel_e4=(q.E.between(4,5)&q.yt.between(-45,-5)).to_numpy(),neck=(q.yt.between(38,60)).to_numpy(),neck_e3=(q.yt.between(38,60)&(q.E<3.5)).to_numpy())
    nd=dict(all=550000,e3=100000,hiE=150000,barrel_e4=40000,neck=50000,neck_e3=12000)
    for c,k in cells.items():
        S,Wt,u=s[k],w[k],pd.factorize(q.id[k])[0]; n=u.max()+1; o=np.argsort(u,kind='stable'); st=np.searchsorted(u[o],np.arange(n+1))
        for r in range(12):
            b=rng.integers(0,n,n); idx=np.concatenate([o[st[i]:st[i+1]] for i in b]); ids=np.repeat(np.arange(n),st[b+1]-st[b]); t=S[idx]+rng.normal(0,3,n)[ids]
            for V in(0.,10.,20.,30.,40.):
                d=S[rng.choice(len(S),nd[c],p=Wt/Wt.sum())]+np.sqrt(9+V)*rng.normal(size=nd[c]); f=fitb(d,t,Wt[idx],ids); O.append((a,c,V,r,n,f['V'],f['eV'],f['chi2'],lib11.fitb_old(d,t,Wt[idx],ids)['V']))
    return O
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(3) as p: O=sum(p.map(job,'ACD',chunksize=1),[])
    O=pd.DataFrame(O,columns='arm cell V rep ndec fitb eV chi2 old'.split()); O.to_csv('cl3.csv',index=False)
    for f in('fitb','old'): O['b']=O[f]-O.V; g=O.groupby(['cell','V']).b; print(f); print(pd.DataFrame(dict(bias=g.mean(),err=g.std()/6,scatter=g.std())).round(2).unstack().to_string())
    O['pull']=(O.fitb-O.V)/O.eV; print(O.groupby(['cell','V'])[['pull']].agg(['mean','std']).round(2).unstack().to_string()); print(O.groupby('cell')[['chi2','eV']].mean()); print('ndf',len(ED)-1+len(lib11.HE)-1-lib11._B.shape[1]-4)
