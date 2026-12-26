"""perrun.py -- tau per run (n = 4, from 25 ms, constant fixed), scatter against statistics; and against run properties -> perrun.csv"""
from main12b import *
def tab(t0):
    r=[]
    for i,x in enumerate(d.R.run):
        k=np.zeros(len(d.R),bool); k[i]=1; o=L_(t0,runs=k,n=4.); g=get(L,runs=k,t0=60.); r.append((x,bl(o['tau']),o['err'],o['chi2']/o['ndf'],o['p'][2],g['n'].sum()/g['cos'].sum(),(d.R.q0+d.R.q1)[i],(d.R.nb0+d.R.nb1)[i],d.R.i_li8[i]))
    return pd.DataFrame(r,columns='run tau err chi2n pcos late_ratio Q nb i8'.split())
for t0 in(20.,28.):
    T=tab(t0); w=1/T.err**2; mu=(w*T.tau).sum()/w.sum(); print(t0,'mean %.3f +- %.3f'%(mu,w.sum()**-.5),'chi2 %.1f/%d'%((w*(T.tau-mu)**2).sum(),len(T)-1)); T['pull']=(T.tau-mu)/T.err; e=T.run%2==0; print(' even',np.average(T.tau[e],weights=w[e]).round(3),'odd',np.average(T.tau[~e],weights=w[~e]).round(3),e.sum(),'corr with i8 %.2f, order %.2f, Q/nb %.2f'%tuple(np.corrcoef(T.pull,x)[0,1] for x in(T.i8,T.run,T.Q/T.nb)))
    # permutations: how often do random halves differ as much as even/odd?
    rng=np.random.default_rng(1); D0=abs(np.average(T.tau[e],weights=w[e])-np.average(T.tau[~e],weights=w[~e])); c=0
    for _ in range(4000): p=rng.permutation(e.to_numpy()); c+=abs(np.average(T.tau[p],weights=w[p])-np.average(T.tau[~p],weights=w[~p]))>=D0
    print(' random halves at least as different: %.4f'%(c/4000)); print(T.sort_values('pull').iloc[[0,1,2,3,-4,-3,-2,-1]].round(2).to_string())
T.to_csv('perrun.csv',index=False)
